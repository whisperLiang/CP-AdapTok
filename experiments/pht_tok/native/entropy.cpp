// The signed model uses Microsoft's DCVC-UF byte-rANS symbol ordering and CDFs.
// Independent PHT records require bounded decoding and a checked flush state.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

template <class T>
using Array = py::array_t<T, py::array::c_style>;
constexpr uint32_t scale_bits = 16;
constexpr uint32_t total = 1u << scale_bits;
constexpr uint32_t state_min = 1u << 23;
constexpr uint32_t enc_renorm_shift = 23 - scale_bits + 8;
constexpr uint16_t bypass_precision = 2;
constexpr uint16_t max_bypass_val = (1u << bypass_precision) - 1;
constexpr ssize_t symbol_limit = 4 * 1024 * 1024;

struct EncSymbol {
    uint16_t start;
    uint16_t freq;
};

static std::array<uint16_t, 256> make_int8_fp16_lut() {
    std::array<uint16_t, 256> lut{};
    for (int raw = 0; raw < 256; ++raw) {
        const int v = static_cast<int8_t>(raw);
        if (v == 0) {
            lut[raw] = 0;
            continue;
        }
        const uint16_t sign = v < 0 ? 0x8000u : 0u;
        const unsigned abs_v = static_cast<unsigned>(v < 0 ? -v : v);
        const unsigned e = 31u - static_cast<unsigned>(__builtin_clz(abs_v));
        const uint16_t exp = static_cast<uint16_t>((e + 15u) << 10);
        const uint16_t mant = e <= 10u
            ? static_cast<uint16_t>((abs_v ^ (1u << e)) << (10u - e))
            : static_cast<uint16_t>((abs_v ^ (1u << e)) >> (e - 10u));
        lut[raw] = sign | exp | mant;
    }
    return lut;
}

static inline void rans_put(uint32_t& r, uint8_t*& ptr, uint32_t start, uint32_t freq) {
    const uint32_t r_max = freq << enc_renorm_shift;
    while (r >= r_max) {
        *(--ptr) = static_cast<uint8_t>(r);
        r >>= 8;
    }
    r = ((r / freq) << scale_bits) + (r % freq) + start;
}

static inline void rans_put_bits(uint32_t& r, uint8_t*& ptr, uint32_t val) {
    constexpr uint32_t freq = 1u << (scale_bits - bypass_precision);
    constexpr uint32_t x_max = freq << enc_renorm_shift;
    while (r >= x_max) {
        *(--ptr) = static_cast<uint8_t>(r);
        r >>= 8;
    }
    r = (r << bypass_precision) | val;
}

static inline void encode_signed_symbol(
    uint8_t*& ptr, uint32_t& r, int32_t symbol, int8_t max_val, const std::vector<EncSymbol>& syms
) {
    int32_t value = std::abs(symbol) * 2 - (symbol > 0);
    if (value >= max_val) {
        const uint32_t raw_val = static_cast<uint32_t>(value - max_val);
        value = max_val;
        uint16_t bypass_bins[24];
        int count = 0;
        int32_t n_bypass = 0;
        while ((raw_val >> (n_bypass * bypass_precision)) != 0) {
            ++n_bypass;
        }
        int32_t rem = n_bypass;
        while (rem >= max_bypass_val) {
            bypass_bins[count++] = max_bypass_val;
            rem -= max_bypass_val;
        }
        bypass_bins[count++] = static_cast<uint16_t>(rem);
        for (int32_t j = 0; j < n_bypass; ++j) {
            bypass_bins[count++] = static_cast<uint16_t>((raw_val >> (j * bypass_precision)) & max_bypass_val);
        }
        for (int k = count - 1; k >= 0; --k) {
            rans_put_bits(r, ptr, bypass_bins[k]);
        }
    }
    rans_put(r, ptr, syms[value].start, syms[value].freq);
}

static inline void rans_flush(uint32_t r, uint8_t*& ptr) {
    ptr -= 4;
    ptr[0] = static_cast<uint8_t>(r >> 0);
    ptr[1] = static_cast<uint8_t>(r >> 8);
    ptr[2] = static_cast<uint8_t>(r >> 16);
    ptr[3] = static_cast<uint8_t>(r >> 24);
}

class Reader {
public:
    explicit Reader(const std::string& payload)
        : Reader(reinterpret_cast<const uint8_t*>(payload.data()), payload.size()) {}

    Reader(const uint8_t* data, std::size_t size)
        : next(data), end(data + size) {
        for (unsigned shift = 0; shift < 32; shift += 8) {
            state |= static_cast<uint32_t>(byte()) << shift;
        }
        if (state < state_min || state >= state_min * 256) fail();
    }

    unsigned read(const int32_t* cdf, ssize_t count, const uint8_t* lookup = nullptr) {
        const auto slot = static_cast<int32_t>(state & (total - 1));
        const auto index = lookup ? lookup[slot] : std::upper_bound(cdf, cdf + count, slot) - cdf - 1;
        state = (cdf[index + 1] - cdf[index]) * (state >> scale_bits) + slot - cdf[index];
        renormalize();
        return index;
    }

    int8_t signed_symbol(const int32_t* cdf, ssize_t count, const uint8_t* lookup = nullptr) {
        unsigned index = read(cdf, count, lookup);
        if (index == count - 2) {
            unsigned n = bits();
            if (n == 3) n += bits();
            if (n > 4) fail();
            unsigned raw = 0;
            for (unsigned i = 0; i < n; ++i) raw |= bits() << (2 * i);
            index += raw;
        }
        if (index > 256) fail();
        return index % 2 ? static_cast<int8_t>((index + 1) / 2) : -static_cast<int>(index / 2);
    }

    void finish() const {
        if (state != state_min || next != end) fail();
    }

private:
    [[noreturn]] static void fail() {
        throw std::invalid_argument("invalid or truncated PHT rANS record");
    }
    uint8_t byte() {
        if (next == end) fail();
        return *next++;
    }
    void renormalize() {
        while (state < state_min) state = (state << 8) | byte();
    }
    unsigned bits() {
        unsigned value = state & 3u;
        state >>= 2;
        renormalize();
        return value;
    }

    const uint8_t* next;
    const uint8_t* end;
    uint32_t state = 0;
};

static void check_cdf(const int32_t* row, ssize_t length) {
    if (length < 3 || length > 257 || row[0] != 0 || row[length - 1] != total
        || std::adjacent_find(row, row + length, std::greater_equal<int32_t>()) != row + length) {
        throw std::invalid_argument("invalid PHT integer CDF");
    }
}

class PartitionPlan {
public:
    PartitionPlan(const std::vector<Array<int32_t>>& masks, int ch, ssize_t flat_size)
        : channels(ch), total_size(flat_size) {
        if (masks.empty() || ch <= 0 || ch % 64 != 0 || flat_size <= 0) {
            throw std::invalid_argument("invalid PHT partition geometry");
        }
        base.reserve(masks.size());
        for (const auto& arr : masks) {
            if (arr.ndim() != 1) throw std::invalid_argument("expected flat mask positions");
            base.emplace_back(arr.data(), arr.data() + arr.size());
        }
    }

    const std::vector<std::vector<int32_t>>& groups(int layers) {
        std::lock_guard<std::mutex> guard(lock);
        auto it = cache.find(layers);
        if (it != cache.end()) return it->second;
        const int m_count = static_cast<int>(base.size());
        if (layers < m_count || layers % m_count != 0 || 64 % (layers / m_count) != 0) {
            throw std::invalid_argument("unsupported progressive layer count");
        }
        const int partitions = layers / m_count;
        const int band_width = 64 / partitions;
        std::vector<std::vector<int32_t>> split(layers);
        for (int m = 0; m < m_count; ++m) {
            const auto& src = base[m];
            for (int b = 0; b < partitions; ++b) {
                split[m * partitions + b].reserve(src.size() / partitions + 16);
            }
            if (partitions == 1) {
                split[m] = src;
            } else {
                for (int32_t pos : src) {
                    const int b = ((pos % channels) % 64) / band_width;
                    split[m * partitions + b].push_back(pos);
                }
            }
        }
        return cache.emplace(layers, std::move(split)).first->second;
    }

    py::tuple active_numpy(Array<bool> keep, int layers) {
        if (keep.ndim() != 1 || keep.size() != total_size) {
            throw std::invalid_argument("invalid keep mask size");
        }
        const auto& grp = groups(layers);
        const bool* keep_ptr = keep.data();
        std::vector<std::vector<int32_t>> selected(layers);
        {
            py::gil_scoped_release unlocked;
            for (int g = 0; g < layers; ++g) {
                const auto& pos = grp[g];
                auto& dst = selected[g];
                dst.reserve(pos.size() / 4 + 16);
                for (int32_t p : pos) {
                    if (keep_ptr[p]) dst.push_back(p);
                }
            }
        }
        py::tuple out(layers);
        for (int g = 0; g < layers; ++g) {
            Array<int64_t> arr(static_cast<ssize_t>(selected[g].size()));
            auto* dst = arr.mutable_data();
            for (std::size_t i = 0; i < selected[g].size(); ++i) {
                dst[i] = selected[g][i];
            }
            out[g] = std::move(arr);
        }
        return out;
    }

    ssize_t size() const { return total_size; }

private:
    int channels;
    ssize_t total_size;
    std::vector<std::vector<int32_t>> base;
    std::unordered_map<int, std::vector<std::vector<int32_t>>> cache;
    std::mutex lock;
};

class SignedDecoder {
public:
    SignedDecoder(Array<int32_t> cdfs, Array<int32_t> sizes, bool dense_lookup) {
        if (cdfs.ndim() != 2 || sizes.ndim() != 1 || sizes.size() != cdfs.shape(0)
            || sizes.size() < 1 || sizes.size() > 16384) {
            throw std::invalid_argument("invalid signed rANS bank");
        }
        for (ssize_t i = 0; i < sizes.size(); ++i) {
            const auto length = *sizes.data(i);
            const auto* row = cdfs.data(i, 0);
            if (length > cdfs.shape(1)) throw std::invalid_argument("truncated rANS table");
            check_cdf(row, length);
            rows.emplace_back(row, row + length);
            if (dense_lookup) {
                auto& map = maps.emplace_back(total);
                for (int symbol = 0; symbol < length - 1; ++symbol) {
                    std::fill(map.begin() + row[symbol], map.begin() + row[symbol + 1], symbol);
                }
            }
        }
    }

    Array<int8_t> y(const std::string& raw, Array<uint8_t> indexes) const {
        if (indexes.ndim() != 1) throw std::invalid_argument("expected flat HT-S indexes");
        return decode(raw, indexes.size(), [&](ssize_t i) { return indexes.data()[i]; });
    }

    Array<int8_t> z(const std::string& raw, int count, unsigned offset, unsigned stride) const {
        if (!stride || offset >= rows.size() || stride > rows.size() - offset) {
            throw std::invalid_argument("invalid hyperprior CDF range");
        }
        return decode(raw, count, [&](ssize_t i) { return offset + i % stride; });
    }

    const std::vector<std::vector<int32_t>>& cdf_rows() const { return rows; }
    const std::vector<std::vector<uint8_t>>& lookup_maps() const { return maps; }

private:
    template<class Select>
    Array<int8_t> decode(const std::string& raw, ssize_t count, Select index_of) const {
        if (count < 0 || count > symbol_limit) throw std::invalid_argument("invalid symbol count");
        Array<int8_t> output(count);
        auto* dst = output.mutable_data();
        {
            py::gil_scoped_release unlocked;
            Reader reader(raw);
            for (ssize_t i = 0; i < count; ++i) {
                const auto index = static_cast<std::size_t>(index_of(i));
                if (index >= rows.size()) throw std::invalid_argument("signed rANS index out of range");
                const auto& row = rows[index];
                dst[i] = reader.signed_symbol(row.data(), row.size(), maps.empty() ? nullptr : maps[index].data());
            }
            reader.finish();
        }
        return output;
    }

    std::vector<std::vector<int32_t>> rows;
    std::vector<std::vector<uint8_t>> maps;
};

class SignedBank {
public:
    SignedBank(Array<int32_t> y_cdfs, Array<int32_t> y_sizes, Array<int32_t> z_cdfs, Array<int32_t> z_sizes)
        : y_dec(y_cdfs, y_sizes, true), z_dec(z_cdfs, z_sizes, true), fp16_lut(make_int8_fp16_lut()) {
        build_enc_tables(y_cdfs, y_sizes, y_enc_syms, y_max_val);
        build_enc_tables(z_cdfs, z_sizes, z_enc_syms, z_max_val);
    }

    py::tuple encode_masked(
        Array<int8_t> z, int cdf_offset, int z_ch,
        Array<int16_t> packed, Array<bool> keep,
        PartitionPlan& plan, int layers
    ) {
        if (z.ndim() != 1 || packed.ndim() != 1 || keep.ndim() != 1 || packed.size() != keep.size()
            || packed.size() != plan.size()) {
            throw std::invalid_argument("invalid tensors for masked rANS encoding");
        }
        const auto& grp = plan.groups(layers);
        const int8_t* z_ptr = z.data();
        const ssize_t z_len = z.size();
        const int16_t* packed_ptr = packed.data();
        const bool* keep_ptr = keep.data();

        std::vector<std::vector<uint8_t>> buffers(layers + 1);
        std::vector<std::size_t> offsets(layers + 1, 0);
        std::string error_msg;
        std::mutex err_lock;

        {
            py::gil_scoped_release unlocked;
            #pragma omp parallel for schedule(dynamic, 1)
            for (int task = 0; task <= layers; ++task) {
                try {
                    if (task == 0) {
                        auto& buf = buffers[0];
                        buf.resize(static_cast<std::size_t>(z_len) * 4 + 8);
                        uint8_t* end = buf.data() + buf.size();
                        uint8_t* ptr = end;
                        uint32_t rans = state_min;
                        for (ssize_t i = z_len; i-- > 0;) {
                            const int32_t idx = static_cast<int32_t>(i % z_ch) + cdf_offset;
                            encode_signed_symbol(ptr, rans, z_ptr[i], z_max_val[idx], z_enc_syms[idx]);
                        }
                        rans_flush(rans, ptr);
                        offsets[0] = static_cast<std::size_t>(ptr - buf.data());
                    } else {
                        const auto& pos = grp[task - 1];
                        auto& buf = buffers[task];
                        buf.resize(pos.size() * 4 + 8);
                        uint8_t* end = buf.data() + buf.size();
                        uint8_t* ptr = end;
                        uint32_t rans = state_min;
                        for (ssize_t idx = static_cast<ssize_t>(pos.size()); idx-- > 0;) {
                            const int32_t p = pos[idx];
                            if (keep_ptr[p]) {
                                const int16_t combined = packed_ptr[p];
                                const int32_t cdf_idx = combined & 0xff;
                                const int32_t s = static_cast<int8_t>(combined >> 8);
                                encode_signed_symbol(ptr, rans, s, y_max_val[cdf_idx], y_enc_syms[cdf_idx]);
                            }
                        }
                        rans_flush(rans, ptr);
                        offsets[task] = static_cast<std::size_t>(ptr - buf.data());
                    }
                } catch (const std::exception& e) {
                    std::lock_guard<std::mutex> guard(err_lock);
                    if (error_msg.empty()) error_msg = e.what();
                }
            }
        }
        if (!error_msg.empty()) throw std::invalid_argument(error_msg);

        py::tuple out(layers + 1);
        for (int task = 0; task <= layers; ++task) {
            const auto& buf = buffers[task];
            const auto off = offsets[task];
            out[task] = py::bytes(reinterpret_cast<const char*>(buf.data() + off), buf.size() - off);
        }
        return out;
    }

    void decode_masked_batch(
        const std::vector<std::string>& payloads, int start_stage,
        Array<uint8_t> indexes, Array<bool> keep, Array<uint16_t> dense_fp16,
        PartitionPlan& plan, int layers
    ) {
        if (indexes.ndim() != 1 || keep.ndim() != 1 || dense_fp16.ndim() != 1
            || indexes.size() != plan.size() || keep.size() != plan.size() || dense_fp16.size() != plan.size()) {
            throw std::invalid_argument("invalid buffers for masked batch decode");
        }
        const int batch_count = static_cast<int>(payloads.size());
        if (start_stage < 0 || start_stage + batch_count > layers) {
            throw std::invalid_argument("masked decode batch exceeds layer count");
        }
        const auto& grp = plan.groups(layers);
        const auto& rows = y_dec.cdf_rows();
        const auto& maps = y_dec.lookup_maps();
        const uint8_t* idx_ptr = indexes.data();
        const bool* keep_ptr = keep.data();
        uint16_t* dst_ptr = dense_fp16.mutable_data();

        std::string error_msg;
        std::mutex err_lock;
        {
            py::gil_scoped_release unlocked;
            #pragma omp parallel for schedule(dynamic, 1) if(batch_count > 1)
            for (int t = 0; t < batch_count; ++t) {
                try {
                    const auto& pos = grp[start_stage + t];
                    Reader reader(payloads[t]);
                    for (int32_t p : pos) {
                        if (keep_ptr[p]) {
                            const std::size_t c_idx = idx_ptr[p];
                            if (c_idx >= rows.size()) {
                                throw std::invalid_argument("signed rANS index out of range");
                            }
                            const auto& row = rows[c_idx];
                            const int8_t sym = reader.signed_symbol(row.data(), row.size(), maps[c_idx].data());
                            dst_ptr[p] = fp16_lut[static_cast<uint8_t>(sym)];
                        }
                    }
                    reader.finish();
                } catch (const std::exception& e) {
                    std::lock_guard<std::mutex> guard(err_lock);
                    if (error_msg.empty()) error_msg = e.what();
                }
            }
        }
        if (!error_msg.empty()) throw std::invalid_argument(error_msg);
    }

    Array<int8_t> decode_z(const std::string& raw, int count, unsigned offset, unsigned stride) const {
        return z_dec.z(raw, count, offset, stride);
    }

private:
    static void build_enc_tables(
        const Array<int32_t>& cdfs, const Array<int32_t>& sizes,
        std::vector<std::vector<EncSymbol>>& out_syms, std::vector<int8_t>& out_max
    ) {
        const ssize_t num = sizes.size();
        const ssize_t cols = cdfs.shape(1);
        out_syms.resize(num);
        out_max.resize(num);
        for (ssize_t i = 0; i < num; ++i) {
            const int32_t len = *sizes.data(i);
            out_max[i] = static_cast<int8_t>(len - 2);
            const int32_t* row = cdfs.data(i, 0);
            auto& vec = out_syms[i];
            vec.resize(cols);
            for (ssize_t j = 0; j < len - 1; ++j) {
                vec[j] = EncSymbol{
                    static_cast<uint16_t>(row[j]),
                    static_cast<uint16_t>(row[j + 1] - row[j])
                };
            }
        }
    }

    SignedDecoder y_dec;
    SignedDecoder z_dec;
    std::vector<std::vector<EncSymbol>> y_enc_syms;
    std::vector<int8_t> y_max_val;
    std::vector<std::vector<EncSymbol>> z_enc_syms;
    std::vector<int8_t> z_max_val;
    std::array<uint16_t, 256> fp16_lut;
};

class PrecisionCoder {
public:
    explicit PrecisionCoder(Array<int32_t> cdfs) {
        if (cdfs.ndim() != 2 || cdfs.shape(0) < 1 || cdfs.shape(1) < 3) {
            throw std::invalid_argument("invalid precision CDF bank");
        }
        columns = cdfs.shape(1);
        for (ssize_t i = 0; i < cdfs.shape(0); ++i) check_cdf(cdfs.data(i, 0), columns);
        tables.assign(cdfs.data(), cdfs.data() + cdfs.size());
    }

    py::bytes encode(Array<uint8_t> values, Array<uint16_t> indexes) const {
        validate(indexes);
        if (values.ndim() != 1 || values.size() != indexes.size()) {
            throw std::invalid_argument("invalid precision symbols");
        }
        std::vector<uint8_t> scratch(2 * values.size() + 4);
        auto* end = scratch.data() + scratch.size();
        auto* cursor = end;
        uint32_t state = state_min;
        {
            py::gil_scoped_release unlocked;
            for (ssize_t i = values.size(); i-- > 0;) {
                const auto value = values.data()[i];
                if (value >= columns - 1) throw std::invalid_argument("precision symbol out of range");
                const auto* cdf = row(indexes.data()[i]);
                const uint32_t frequency = cdf[value + 1] - cdf[value];
                const uint32_t maximum = frequency << (23 - scale_bits + 8);
                while (state >= maximum) {
                    *--cursor = static_cast<uint8_t>(state);
                    state >>= 8;
                }
                state = ((state / frequency) << scale_bits) + state % frequency + cdf[value];
            }
        }
        cursor -= 4;
        for (unsigned shift = 0; shift < 32; shift += 8) cursor[shift / 8] = state >> shift;
        return py::bytes(reinterpret_cast<const char*>(cursor), end - cursor);
    }

    Array<uint8_t> decode(const std::string& raw, Array<uint16_t> indexes) const {
        validate(indexes);
        Array<uint8_t> output(indexes.size());
        auto* dst = output.mutable_data();
        {
            py::gil_scoped_release unlocked;
            Reader reader(raw);
            for (ssize_t i = 0; i < indexes.size(); ++i) {
                dst[i] = reader.read(row(indexes.data()[i]), columns);
            }
            reader.finish();
        }
        return output;
    }

private:
    void validate(const Array<uint16_t>& indexes) const {
        if (indexes.ndim() != 1 || indexes.size() > symbol_limit) {
            throw std::invalid_argument("invalid precision indexes");
        }
    }
    const int32_t* row(uint16_t index) const {
        if (static_cast<std::size_t>(index) >= tables.size() / columns) {
            throw std::invalid_argument("precision rANS index out of range");
        }
        return tables.data() + columns * index;
    }

    ssize_t columns;
    std::vector<int32_t> tables;
};

PYBIND11_MODULE(pht_entropy_native, module) {
    py::class_<PartitionPlan>(module, "PartitionPlan")
        .def(py::init<const std::vector<Array<int32_t>>&, int, ssize_t>())
        .def("active_numpy", &PartitionPlan::active_numpy);
    py::class_<SignedDecoder>(module, "SignedDecoder")
        .def(py::init<Array<int32_t>, Array<int32_t>, bool>())
        .def("y", &SignedDecoder::y)
        .def("z", &SignedDecoder::z);
    py::class_<SignedBank>(module, "SignedBank")
        .def(py::init<Array<int32_t>, Array<int32_t>, Array<int32_t>, Array<int32_t>>())
        .def("encode_masked", &SignedBank::encode_masked)
        .def("decode_masked_batch", &SignedBank::decode_masked_batch)
        .def("decode_z", &SignedBank::decode_z);
    py::class_<PrecisionCoder>(module, "PrecisionCoder")
        .def(py::init<Array<int32_t>>())
        .def("encode", &PrecisionCoder::encode)
        .def("decode", &PrecisionCoder::decode);
}
