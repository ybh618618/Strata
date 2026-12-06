// src/q4lite/q4_vision_io.hpp - strata-vision SVE1 embeddings reader, 3D M-RoPE position table builder, and image prefix-reuse matcher for GENI / BGENI.
//
// Wire format produced by `strata-vision` (and concatenated by `terminal/serve/server.py` for GENI / BGENI requests):
//   One or more sequential SVE1 records in prompt order:
//     int32_t hdr[5] = { 0x31455653 ('SVE1'), n, nx, ny, n_embd }   with nx >= 1, ny >= 1, nx * ny == n, n_embd == model.cfg.D
//     float   rows[n * n_embd]                                       (plain-domain float32 visual embeddings)
//
// Each record maps to a contiguous run of `n` <|image_pad|> tokens (id 248056 for Qwen4-35B-A3B).
// 3D M-RoPE positions (matching llama.cpp mtmd / engine/src/program/generate.cpp):
//   - text token at prompt cell i:           (p, p, p),       p += 1
//   - image token j (0 <= j < n) at cell i+j: (p, p + y, p + x) where y = j / nx, x = j % nx; after image: p += max(nx, ny)
//   - decode cell c >= prompt_len:           (p + (c - prompt_len), p + (c - prompt_len), p + (c - prompt_len))
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace strata::q4lite {

inline constexpr int kImagePadToken = 248056;      // <|image_pad|> (qwen4exp.ple.image_token_id)
inline constexpr int32_t kSve1Magic = 0x31455653;  // 'SVE1' little-endian

struct ImgTag {
    int pos = 0;         // start token index in the prompt
    int n = 0;           // number of <|image_pad|> tokens
    uint64_t hash = 0;   // FNV-1a over {n, nx, ny} + img_key (or raw float embeddings)
    bool operator==(const ImgTag& o) const { return pos == o.pos && n == o.n && hash == o.hash; }
    bool operator!=(const ImgTag& o) const { return !(*this == o); }
};

struct VisionSpan {
    int start_pos = 0;   // prompt cell index of first <|image_pad|> token
    int n_tokens = 0;    // number of consecutive <|image_pad|> tokens
    size_t row_off = 0;  // float offset in VisionPrompt::rows
};

struct VisionPrompt {
    std::vector<float> rows;        // concatenated float32 visual embeddings [total_img_tokens * D]
    std::vector<VisionSpan> spans;  // image spans in prompt order
    std::vector<ImgTag> imgs;       // per-image cache tags for prefix reuse
    std::vector<int32_t> mrope;     // [cells * 3] (t, h, w) for every cell 0 .. cells-1
    int delta = 0;                  // p_end - prompt_len
    bool empty() const { return spans.empty(); }
};

namespace vision_detail {

inline uint64_t fnv1a_64(const void* data, size_t len, uint64_t h = 14695981039346656037ull) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}

}  // namespace vision_detail

// Parses `path` (concatenated SVE1 records), matches each record to a <|image_pad|> run in `ids`,
// computes per-image cache hashes (`img_keys` if provided, else raw floats), and populates `out.mrope`
// for all `cells` cells (prompt cells 0..T0-1 and decode cells T0..cells-1).
inline bool load_vision_prompt(const std::string& path, const std::vector<int>& ids, int D, int cells,
                               const std::vector<uint64_t>& img_keys, VisionPrompt& out, std::string& err) {
    out = VisionPrompt{};
    if (D <= 0) { err = "vision: invalid hidden dimension"; return false; }
    const int T0 = static_cast<int>(ids.size());
    if (T0 > cells) { err = "prompt (" + std::to_string(T0) + " tokens) exceeds position table (" + std::to_string(cells) + ")"; return false; }

    struct ImgRec { int64_t n, nx, ny; size_t off; };
    std::vector<ImgRec> imgs;

    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open " + path; return false; }
    for (;;) {
        int32_t hdr[5] = {0, 0, 0, 0, 0};
        f.read(reinterpret_cast<char*>(hdr), static_cast<std::streamsize>(sizeof(hdr)));
        const std::streamsize got = f.gcount();
        if (got == 0) break;
        if (got != static_cast<std::streamsize>(sizeof(hdr)) || hdr[0] != kSve1Magic ||
            hdr[1] < 1 || hdr[2] < 1 || hdr[3] < 1 ||
            static_cast<int64_t>(hdr[2]) * static_cast<int64_t>(hdr[3]) != static_cast<int64_t>(hdr[1]) ||
            hdr[4] != static_cast<int32_t>(D)) {
            err = "bad embeddings file (expected strata-vision records of width " + std::to_string(D) + ")";
            return false;
        }
        const size_t off = out.rows.size();
        const size_t cnt = static_cast<size_t>(hdr[1]) * static_cast<size_t>(D);
        out.rows.resize(off + cnt);
        const std::streamsize need_bytes = static_cast<std::streamsize>(cnt * sizeof(float));
        f.read(reinterpret_cast<char*>(out.rows.data() + off), need_bytes);
        if (f.gcount() != need_bytes) {
            err = "short embeddings file";
            return false;
        }
        imgs.push_back({static_cast<int64_t>(hdr[1]), static_cast<int64_t>(hdr[2]), static_cast<int64_t>(hdr[3]), off});
    }
    f.close();

    out.mrope.assign(static_cast<size_t>(cells) * 3, 0);
    auto put = [&](int64_t c, int64_t t, int64_t h, int64_t w) {
        const size_t idx = static_cast<size_t>(c) * 3;
        out.mrope[idx + 0] = static_cast<int32_t>(t);
        out.mrope[idx + 1] = static_cast<int32_t>(h);
        out.mrope[idx + 2] = static_cast<int32_t>(w);
    };

    int64_t p = 0;
    int i = 0;
    size_t k = 0;
    while (i < T0) {
        if (ids[static_cast<size_t>(i)] != kImagePadToken) {
            put(i, p, p, p);
            ++p;
            ++i;
            continue;
        }
        if (k >= imgs.size()) {
            err = "the prompt has more images than the embeddings file";
            return false;
        }
        const ImgRec& im = imgs[k++];
        if (static_cast<int64_t>(i) + im.n > static_cast<int64_t>(T0)) {
            err = "image " + std::to_string(k) + " has " + std::to_string(im.n) + " rows but fewer <|image_pad|> tokens";
            return false;
        }
        for (int64_t j = 0; j < im.n; ++j) {
            if (ids[static_cast<size_t>(i + j)] != kImagePadToken) {
                err = "image " + std::to_string(k) + " has " + std::to_string(im.n) + " rows but fewer <|image_pad|> tokens";
                return false;
            }
        }
        const int64_t grid[3] = {im.n, im.nx, im.ny};
        uint64_t h = vision_detail::fnv1a_64(grid, sizeof(grid));
        if (img_keys.size() == imgs.size()) {
            h = vision_detail::fnv1a_64(&img_keys[k - 1], sizeof(uint64_t), h);
        } else {
            h = vision_detail::fnv1a_64(out.rows.data() + im.off, static_cast<size_t>(im.n) * static_cast<size_t>(D) * sizeof(float), h);
        }
        out.imgs.push_back(ImgTag{i, static_cast<int>(im.n), h});
        out.spans.push_back(VisionSpan{i, static_cast<int>(im.n), im.off});
        for (int64_t j = 0; j < im.n; ++j) {
            const int64_t y = j / im.nx;
            const int64_t x = j % im.nx;
            put(i + j, p, p + y, p + x);
        }
        i += static_cast<int>(im.n);
        p += (std::max)(im.nx, im.ny);
    }
    if (k != imgs.size()) {
        err = "the embeddings file has more images than the prompt";
        return false;
    }
    if (T0 > 0 && ids[static_cast<size_t>(T0 - 1)] == kImagePadToken) {
        err = "the prompt cannot end in an image";
        return false;
    }
    for (int64_t c = T0; c < static_cast<int64_t>(cells); ++c) {
        const int64_t tp = p + (c - T0);
        put(c, tp, tp, tp);
    }
    out.delta = static_cast<int>(p - T0);
    return true;
}

// Clamps a token-level common prefix length so it never reuses past a diverging image (different position, count, or hash).
inline int vision_prefix_common(int tok_common, const std::vector<ImgTag>& res_imgs, const std::vector<ImgTag>& req_imgs) {
    if (res_imgs.empty() && req_imgs.empty()) return tok_common;
    int lim = tok_common;
    size_t a = 0, b = 0;
    while (a < res_imgs.size() && res_imgs[a].pos < lim) {
        if (b >= req_imgs.size() || req_imgs[b].pos >= lim) {
            lim = (std::min)(lim, res_imgs[a].pos);
            break;
        }
        if (res_imgs[a] != req_imgs[b]) {
            lim = (std::min)(lim, (std::min)(res_imgs[a].pos, req_imgs[b].pos));
            break;
        }
        ++a;
        ++b;
    }
    if (b < req_imgs.size() && req_imgs[b].pos < lim) {
        lim = (std::min)(lim, req_imgs[b].pos);
    }
    return lim;
}

}  // namespace strata::q4lite
