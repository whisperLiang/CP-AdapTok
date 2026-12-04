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
    uint32_t rcp_freq;
    uint32_t rcp_shift;
};

static inline EncSymbol make_enc_symbol(uint16_t start, uint16_t freq) {
    EncSymbol sym{};
    sym.start = start;
    sym.freq = freq;
    if (freq <= 1) {
        sym.rcp_freq = 0;
        sym.rcp_shift = 0;
    } else {
        uint32_t shift = 0;
        while ((1u << shift) < freq) ++shift;
        // Exact unsigned 32-bit division by freq using 64-bit multiply-high:
        // q = ((uint64_t)r * rcp_freq) >> (32 + shift - 1)
        const uint32_t k = shift - 1;
        const uint64_t num = (1ull << (32 + k)) + freq - 1;
        sym.rcp_freq = static_cast<uint32_t>(num / freq);
        sym.rcp_shift = 32 + k;
    }
    return sym;
}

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

static inline void rans_put(uint32_t& r, uint8_t*& ptr, const EncSymbol& sym) {
    const uint32_t freq = sym.freq;
    const uint32_t r_max = freq << enc_renorm_shift;
    while (r >= r_max) {
        *(--ptr) = static_cast<uint8_t>(r);
        r >>= 8;
    }
    if (freq == 1) {
        r = (r << scale_bits) + sym.start;
    } else {
        const uint32_t q = static_cast<uint32_t>((static_cast<uint64_t>(r) * sym.rcp_freq) >> sym.rcp_shift);
        const uint32_t rem = r - q * freq;
        r = (q << scale_bits) + rem + sym.start;
    }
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
    uint8_t*& ptr, uint32_t& r, int32_t symbol, int32_t max_val, const EncSymbol* __restrict__ syms
) {
    int32_t value = std::abs(symbol) * 2 - (symbol > 0);
    if (__builtin_expect(value >= max_val, 0)) {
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
    rans_put(r, ptr, syms[value]);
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
        if (size < 4) fail();
        state = static_cast<uint32_t>(next[0])
              | (static_cast<uint32_t>(next[1]) << 8)
              | (static_cast<uint32_t>(next[2]) << 16)
              | (static_cast<uint32_t>(next[3]) << 24);
        next += 4;
        if (state < state_min || state >= state_min * 256) fail();
    }

    inline int8_t signed_symbol(const int32_t* __restrict__ cdf, int32_t max_val) {
        const int32_t slot = static_cast<int32_t>(state & (total - 1));
        int32_t s = 0;
        if (__builtin_expect(slot >= cdf[1], 0)) {
            if (__builtin_expect(max_val <= 8 || slot < cdf[8], 1)) {
                s = 2;
                while (cdf[s] <= slot) ++s;
                --s;
            } else {
                s = static_cast<int32_t>(std::upper_bound(cdf + 8, cdf + max_val + 2, slot) - cdf) - 1;
            }
        }
        state = static_cast<uint32_t>(cdf[s + 1] - cdf[s]) * (state >> scale_bits)
              + static_cast<uint32_t>(slot - cdf[s]);
        renormalize();
        if (__builtin_expect(s == max_val, 0)) {
            unsigned n = bits();
            if (n == 3) n += bits();
            if (n > 4) fail();
            unsigned raw = 0;
            for (unsigned i = 0; i < n; ++i) raw |= bits() << (2 * i);
            s += static_cast<int32_t>(raw);
        }
        if (__builtin_expect(static_cast<unsigned>(s) > 256u, 0)) fail();
        return (s & 1) ? static_cast<int8_t>((s + 1) >> 1) : static_cast<int8_t>(-(s >> 1));
    }

    void finish() const {
        if (state != state_min || next != end) fail();
    }

private:
    [[noreturn]] static void fail() {
        throw std::invalid_argument("invalid or truncated PHT rANS record");
    }
    inline uint8_t byte() {
        if (__builtin_expect(next == end, 0)) fail();
        return *next++;
    }
    inline void renormalize() {
        while (state < state_min) state = (state << 8) | byte();
    }
    inline unsigned bits() {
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

    py::tuple flat_order(int layers) {
        const auto& grp = groups(layers);
        Array<int32_t> order(total_size);
        Array<int64_t> bounds(layers + 1);
        int32_t* order_ptr = order.mutable_data();
        int64_t* bounds_ptr = bounds.mutable_data();
        int64_t cursor = 0;
        bounds_ptr[0] = 0;
        for (int g = 0; g < layers; ++g) {
            const auto& pos = grp[g];
            std::copy(pos.begin(), pos.end(), order_ptr + cursor);
            cursor += static_cast<int64_t>(pos.size());
            bounds_ptr[g + 1] = cursor;
        }
        return py::make_tuple(std::move(order), std::move(bounds));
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
    SignedDecoder(Array<int32_t> cdfs, Array<int32_t> sizes) {
        if (cdfs.ndim() != 2 || sizes.ndim() != 1 || sizes.size() != cdfs.shape(0)
            || sizes.size() < 1 || sizes.size() > 16384) {
            throw std::invalid_argument("invalid signed rANS bank");
        }
        num_rows = static_cast<std::size_t>(sizes.size());
        stride = static_cast<std::size_t>(cdfs.shape(1));
        flat_cdfs.assign(num_rows * stride, 0);
        max_vals.resize(num_rows);
        for (std::size_t i = 0; i < num_rows; ++i) {
            const auto length = *sizes.data(static_cast<ssize_t>(i));
            const auto* row = cdfs.data(static_cast<ssize_t>(i), 0);
            if (length > cdfs.shape(1)) throw std::invalid_argument("truncated rANS table");
            check_cdf(row, length);
            std::copy(row, row + length, flat_cdfs.data() + i * stride);
            max_vals[i] = static_cast<int32_t>(length - 2);
        }
    }

    void decode_z_ptr(const std::string& raw, int8_t* dst, ssize_t count, unsigned offset, unsigned ch) const {
        if (count < 0 || count > symbol_limit) throw std::invalid_argument("invalid symbol count");
        if (!ch || offset >= num_rows || ch > num_rows - offset) {
            throw std::invalid_argument("invalid hyperprior CDF range");
        }
        const int32_t* __restrict__ cdf_base = flat_cdfs.data() + static_cast<std::size_t>(offset) * stride;
        const int32_t* __restrict__ mv_base = max_vals.data() + offset;
        Reader reader(raw);
        unsigned c = 0;
        for (ssize_t i = 0; i < count; ++i) {
            dst[i] = reader.signed_symbol(cdf_base + static_cast<std::size_t>(c) * stride, mv_base[c]);
            if (++c == ch) c = 0;
        }
        reader.finish();
    }

    Array<int8_t> z(const std::string& raw, int count, unsigned offset, unsigned ch) const {
        if (count < 0 || count > symbol_limit) throw std::invalid_argument("invalid symbol count");
        if (!ch || offset >= num_rows || ch > num_rows - offset) {
            throw std::invalid_argument("invalid hyperprior CDF range");
        }
        Array<int8_t> output(count);
        auto* dst = output.mutable_data();
        {
            py::gil_scoped_release unlocked;
            decode_z_ptr(raw, dst, count, offset, ch);
        }
        return output;
    }

    const int32_t* cdf_data() const { return flat_cdfs.data(); }
    const int32_t* max_val_data() const { return max_vals.data(); }
    std::size_t row_count() const { return num_rows; }
    std::size_t row_stride() const { return stride; }

private:
    std::size_t num_rows = 0;
    std::size_t stride = 0;
    std::vector<int32_t> flat_cdfs;
    std::vector<int32_t> max_vals;
};

class SignedBank {
public:
    SignedBank(Array<int32_t> y_cdfs, Array<int32_t> y_sizes, Array<int32_t> z_cdfs, Array<int32_t> z_sizes)
        : y_dec(y_cdfs, y_sizes), z_dec(z_cdfs, z_sizes), fp16_lut(make_int8_fp16_lut()) {
        build_enc_tables(y_cdfs, y_sizes, y_enc_syms, y_enc_stride, y_max_val);
        build_enc_tables(z_cdfs, z_sizes, z_enc_syms, z_enc_stride, z_max_val);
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

        ensure_scratch(layers + 1);
        std::vector<std::size_t> offsets(layers + 1, 0);
        std::string error_msg;
        std::mutex err_lock;

        {
            py::gil_scoped_release unlocked;
            #pragma omp parallel for schedule(dynamic, 1)
            for (int task = 0; task <= layers; ++task) {
                try {
                    auto& buf = enc_scratch[task];
                    if (task == 0) {
                        const std::size_t need = static_cast<std::size_t>(z_len) * 8 + 16;
                        if (buf.size() < need) buf.resize(need);
                        uint8_t* ptr = buf.data() + buf.size();
                        uint32_t rans = state_min;
                        const EncSymbol* z_base = z_enc_syms.data() + static_cast<std::size_t>(cdf_offset) * z_enc_stride;
                        const int32_t* mv_base = z_max_val.data() + cdf_offset;
                        for (ssize_t i = z_len; i-- > 0;) {
                            const int32_t c = static_cast<int32_t>(i % z_ch);
                            encode_signed_symbol(ptr, rans, z_ptr[i], mv_base[c],
                                                 z_base + static_cast<std::size_t>(c) * z_enc_stride);
                        }
                        rans_flush(rans, ptr);
                        offsets[0] = static_cast<std::size_t>(ptr - buf.data());
                    } else {
                        const auto& pos = grp[task - 1];
                        const std::size_t need = pos.size() * 8 + 16;
                        if (buf.size() < need) buf.resize(need);
                        uint8_t* ptr = buf.data() + buf.size();
                        uint32_t rans = state_min;
                        const EncSymbol* y_base = y_enc_syms.data();
                        const int32_t* mv_base = y_max_val.data();
                        for (ssize_t idx = static_cast<ssize_t>(pos.size()); idx-- > 0;) {
                            const int32_t p = pos[idx];
                            if (keep_ptr[p]) {
                                const int16_t combined = packed_ptr[p];
                                const int32_t cdf_idx = combined & 0xff;
                                const int32_t s = static_cast<int8_t>(combined >> 8);
                                encode_signed_symbol(ptr, rans, s, mv_base[cdf_idx],
                                                     y_base + static_cast<std::size_t>(cdf_idx) * y_enc_stride);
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
            const auto& buf = enc_scratch[task];
            const auto off = offsets[task];
            out[task] = py::bytes(reinterpret_cast<const char*>(buf.data() + off), buf.size() - off);
        }
        return out;
    }

    py::tuple encode_compacted(
        Array<int8_t> z, int cdf_offset, int z_ch,
        Array<int16_t> compact_packed, Array<int64_t> layer_offsets, int layers
    ) {
        if (z.ndim() != 1 || compact_packed.ndim() != 1 || layer_offsets.ndim() != 1
            || layer_offsets.size() != layers + 1) {
            throw std::invalid_argument("invalid tensors for compacted rANS encoding");
        }
        const int8_t* z_ptr = z.data();
        const ssize_t z_len = z.size();
        const int16_t* packed_ptr = compact_packed.data();
        const int64_t* off_ptr = layer_offsets.data();
        if (off_ptr[0] != 0 || off_ptr[layers] > compact_packed.size()) {
            throw std::invalid_argument("invalid compacted layer offsets");
        }

        ensure_scratch(layers + 1);
        std::vector<std::size_t> offsets(layers + 1, 0);
        std::string error_msg;
        std::mutex err_lock;

        {
            py::gil_scoped_release unlocked;
            #pragma omp parallel for schedule(dynamic, 1)
            for (int task = 0; task <= layers; ++task) {
                try {
                    auto& buf = enc_scratch[task];
                    if (task == 0) {
                        const std::size_t need = static_cast<std::size_t>(z_len) * 8 + 16;
                        if (buf.size() < need) buf.resize(need);
                        uint8_t* ptr = buf.data() + buf.size();
                        uint32_t rans = state_min;
                        const EncSymbol* z_base = z_enc_syms.data() + static_cast<std::size_t>(cdf_offset) * z_enc_stride;
                        const int32_t* mv_base = z_max_val.data() + cdf_offset;
                        for (ssize_t i = z_len; i-- > 0;) {
                            const int32_t c = static_cast<int32_t>(i % z_ch);
                            encode_signed_symbol(ptr, rans, z_ptr[i], mv_base[c],
                                                 z_base + static_cast<std::size_t>(c) * z_enc_stride);
                        }
                        rans_flush(rans, ptr);
                        offsets[0] = static_cast<std::size_t>(ptr - buf.data());
                    } else {
                        const int64_t start = off_ptr[task - 1];
                        const int64_t end = off_ptr[task];
                        const std::size_t count = static_cast<std::size_t>(end - start);
                        const std::size_t need = count * 8 + 16;
                        if (buf.size() < need) buf.resize(need);
                        uint8_t* ptr = buf.data() + buf.size();
                        uint32_t rans = state_min;
                        const EncSymbol* y_base = y_enc_syms.data();
                        const int32_t* mv_base = y_max_val.data();
                        for (int64_t i = end; i-- > start;) {
                            const int16_t combined = packed_ptr[i];
                            const int32_t cdf_idx = combined & 0xff;
                            const int32_t s = static_cast<int8_t>(combined >> 8);
                            encode_signed_symbol(ptr, rans, s, mv_base[cdf_idx],
                                                 y_base + static_cast<std::size_t>(cdf_idx) * y_enc_stride);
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
            const auto& buf = enc_scratch[task];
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
        const int32_t* cdf_data = y_dec.cdf_data();
        const int32_t* mv_data = y_dec.max_val_data();
        const std::size_t nrows = y_dec.row_count();
        const std::size_t rstride = y_dec.row_stride();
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
                            if (__builtin_expect(c_idx >= nrows, 0)) {
                                throw std::invalid_argument("signed rANS index out of range");
                            }
                            const int8_t sym = reader.signed_symbol(cdf_data + c_idx * rstride, mv_data[c_idx]);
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

    void decode_compacted_batch(
        const std::vector<std::string>& payloads, int start_stage,
        Array<uint8_t> compact_indexes, Array<int64_t> layer_offsets,
        Array<int8_t> dst_symbols, int layers
    ) {
        if (compact_indexes.ndim() != 1 || layer_offsets.ndim() != 1 || dst_symbols.ndim() != 1
            || layer_offsets.size() != layers + 1) {
            throw std::invalid_argument("invalid buffers for compacted batch decode");
        }
        const int batch_count = static_cast<int>(payloads.size());
        if (start_stage < 0 || start_stage + batch_count > layers) {
            throw std::invalid_argument("compacted decode batch exceeds layer count");
        }
        const int64_t* off_ptr = layer_offsets.data();
        const int64_t slice_end = off_ptr[start_stage + batch_count];
        if (slice_end > compact_indexes.size() || slice_end > dst_symbols.size()) {
            throw std::invalid_argument("compacted decode slice out of bounds");
        }
        const int32_t* cdf_data = y_dec.cdf_data();
        const int32_t* mv_data = y_dec.max_val_data();
        const std::size_t nrows = y_dec.row_count();
        const std::size_t rstride = y_dec.row_stride();
        const uint8_t* idx_ptr = compact_indexes.data();
        int8_t* dst_ptr = dst_symbols.mutable_data();

        std::string error_msg;
        std::mutex err_lock;
        {
            py::gil_scoped_release unlocked;
            #pragma omp parallel for schedule(dynamic, 1) if(batch_count > 1)
            for (int t = 0; t < batch_count; ++t) {
                try {
                    const int64_t start = off_ptr[start_stage + t];
                    const int64_t end = off_ptr[start_stage + t + 1];
                    Reader reader(payloads[t]);
                    for (int64_t i = start; i < end; ++i) {
                        const std::size_t c_idx = idx_ptr[i];
                        if (__builtin_expect(c_idx >= nrows, 0)) {
                            throw std::invalid_argument("signed rANS index out of range");
                        }
                        dst_ptr[i] = reader.signed_symbol(cdf_data + c_idx * rstride, mv_data[c_idx]);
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

    void decode_z_into(const std::string& raw, Array<int8_t> dst, unsigned offset, unsigned ch) const {
        if (dst.ndim() != 1) throw std::invalid_argument("decode_z_into requires a 1D int8 array");
        int8_t* dst_ptr = dst.mutable_data();
        const ssize_t count = dst.size();
        {
            py::gil_scoped_release unlocked;
            z_dec.decode_z_ptr(raw, dst_ptr, count, offset, ch);
        }
    }

private:
    void ensure_scratch(int count) {
        if (static_cast<int>(enc_scratch.size()) < count) {
            enc_scratch.resize(count);
        }
    }

    static void build_enc_tables(
        const Array<int32_t>& cdfs, const Array<int32_t>& sizes,
        std::vector<EncSymbol>& out_syms, std::size_t& out_stride, std::vector<int32_t>& out_max
    ) {
        const ssize_t num = sizes.size();
        const ssize_t cols = cdfs.shape(1);
        out_stride = static_cast<std::size_t>(cols);
        out_syms.assign(static_cast<std::size_t>(num) * out_stride, EncSymbol{});
        out_max.resize(static_cast<std::size_t>(num));
        for (ssize_t i = 0; i < num; ++i) {
            const int32_t len = *sizes.data(i);
            out_max[i] = len - 2;
            const int32_t* row = cdfs.data(i, 0);
            EncSymbol* dst = out_syms.data() + static_cast<std::size_t>(i) * out_stride;
            for (ssize_t j = 0; j < len - 1; ++j) {
                dst[j] = make_enc_symbol(
                    static_cast<uint16_t>(row[j]),
                    static_cast<uint16_t>(row[j + 1] - row[j])
                );
            }
        }
    }

    SignedDecoder y_dec;
    SignedDecoder z_dec;
    std::vector<EncSymbol> y_enc_syms;
    std::size_t y_enc_stride = 0;
    std::vector<int32_t> y_max_val;
    std::vector<EncSymbol> z_enc_syms;
    std::size_t z_enc_stride = 0;
    std::vector<int32_t> z_max_val;
    std::array<uint16_t, 256> fp16_lut;
    std::vector<std::vector<uint8_t>> enc_scratch;
};

PYBIND11_MODULE(pht_entropy_native, module) {
    py::class_<PartitionPlan>(module, "PartitionPlan")
        .def(py::init<const std::vector<Array<int32_t>>&, int, ssize_t>())
        .def("flat_order", &PartitionPlan::flat_order)
        .def("active_numpy", &PartitionPlan::active_numpy);
    py::class_<SignedBank>(module, "SignedBank")
        .def(py::init<Array<int32_t>, Array<int32_t>, Array<int32_t>, Array<int32_t>>())
        .def("encode_masked", &SignedBank::encode_masked)
        .def("encode_compacted", &SignedBank::encode_compacted)
        .def("decode_masked_batch", &SignedBank::decode_masked_batch)
        .def("decode_compacted_batch", &SignedBank::decode_compacted_batch)
        .def("decode_z", &SignedBank::decode_z)
        .def("decode_z_into", &SignedBank::decode_z_into);
}
