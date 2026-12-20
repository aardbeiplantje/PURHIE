/* FLUX.2 dev's LoRA mapping (see flux2_lora.h): host only, names and shapes. */
#include "flux2_lora.h"
#include "sd_device.h"

#include <algorithm>
#include <set>

namespace flux2 {

namespace {

const char* const kA = ".lora_A.weight";
const char* const kB = ".lora_B.weight";
const char* const kBflPrefix = "diffusion_model.";
const char* const kDiffPrefix = "transformer.transformer_blocks.";

bool ends_with(const std::string& s, const std::string& t) {
    return s.size() >= t.size() && s.compare(s.size() - t.size(), t.size(), t) == 0;
}

bool starts_with(const std::string& s, const std::string& t) { return s.compare(0, t.size(), t) == 0; }

/* the dev tensor name of a diffusers double-stream module ("transformer.transformer_blocks.N.attn.to_q" -> the fused qkv slice):
 * false when the module is not one of the eight attention projections */
bool diffusers_target(const std::string& module, LoraTarget& t, int& slice) {
    if (!starts_with(module, kDiffPrefix)) return false;
    const std::string rest = module.substr(std::string(kDiffPrefix).size());  /* "N.attn.to_q" */
    const size_t dot = rest.find('.');
    if (dot == std::string::npos) return false;
    const std::string n = rest.substr(0, dot);
    const std::string proj = rest.substr(dot + 1);
    if (n.empty() || n.find_first_not_of("0123456789") != std::string::npos) return false;
    const std::string b = "double_blocks." + n;
    struct Map { const char* name; const char* weight; int slice; };  /* slice: 0 q, 1 k, 2 v; -1 not a slice */
    static const Map maps[] = {
        {"attn.to_q", "img_attn.qkv", 0},     {"attn.to_k", "img_attn.qkv", 1},     {"attn.to_v", "img_attn.qkv", 2},
        {"attn.add_q_proj", "txt_attn.qkv", 0}, {"attn.add_k_proj", "txt_attn.qkv", 1}, {"attn.add_v_proj", "txt_attn.qkv", 2},
        {"attn.to_out.0", "img_attn.proj", -1}, {"attn.to_add_out", "txt_attn.proj", -1},
    };
    for (const Map& m : maps) {
        if (proj != m.name) continue;
        t.weight = b + "." + m.weight + ".weight";
        t.slice = m.slice >= 0;
        slice = m.slice;
        return true;
    }
    return false;
}

bool shape_of(const zimage::SafeTensors& st, const std::string& name, std::vector<size_t>& shape) {
    std::string dt;
    return st.info(name, dt, shape);
}

}  // namespace

std::vector<std::string> lora_modules(const zimage::SafeTensors& lora) {
    std::set<std::string> out;
    for (const std::string& n : lora.names()) {
        if (!ends_with(n, kA)) continue;
        const std::string base = n.substr(0, n.size() - std::string(kA).size());
        if (lora.has(base + kB)) out.insert(base);
    }
    return std::vector<std::string>(out.begin(), out.end());
}

bool lora_plan(const zimage::SafeTensors& lora, const zimage::SafeTensors& dit, std::vector<LoraTarget>& plan, std::string& error) {
    plan.clear();
    error.clear();
    const std::vector<std::string> modules = lora_modules(lora);
    if (modules.empty()) { error = "no LoRA modules (lora_A.weight and lora_B.weight) in the file"; return false; }
    std::vector<std::string> bad;
    for (const std::string& m : modules) {
        LoraTarget t;
        t.module = m;
        std::vector<size_t> a, b;
        if (!shape_of(lora, m + kA, a) || !shape_of(lora, m + kB, b) || a.size() != 2 || b.size() != 2) {
            bad.push_back(m + ": lora_A/lora_B missing or not 2-D");
            continue;
        }
        if (a[0] != b[1]) { bad.push_back(m + ": rank of A and B differ"); continue; }
        t.rank = a[0];
        t.in = a[1];
        t.rows = b[0];

        if (starts_with(m, kBflPrefix)) {
            t.weight = m.substr(std::string(kBflPrefix).size()) + ".weight";
            t.slice = false;
        } else {
            int slice = -1;
            if (!diffusers_target(m, t, slice)) { bad.push_back(m + ": no target in dev"); continue; }
            t.row0 = slice > 0 ? static_cast<size_t>(slice) : 0;  /* the slice index for now: scaled by the width below */
        }

        std::vector<size_t> w;
        if (!shape_of(dit, t.weight, w) || w.size() != 2) {
            bad.push_back(m + ": " + t.weight + " is not in dev");
            continue;
        }
        if (t.slice) {
            /* the fused qkv is [3D][D]: slice k is rows [k D, (k + 1) D) */
            const size_t d = w[1];
            if (w[0] != 3 * d) { bad.push_back(m + ": " + t.weight + " is not a fused qkv"); continue; }
            t.row0 *= d;
            t.rows = d;
        }
        if (t.in != w[1]) { bad.push_back(m + ": input " + std::to_string(t.in) + " is not " + std::to_string(w[1])); continue; }
        if (!t.slice && t.rows != w[0]) { bad.push_back(m + ": output " + std::to_string(t.rows) + " is not " + std::to_string(w[0])); continue; }
        if (t.slice && t.rows != w[1]) { bad.push_back(m + ": slice output is not the width"); continue; }
        plan.push_back(t);
    }
    if (!bad.empty()) {
        error = std::to_string(bad.size()) + " module(s) do not map to dev:";
        for (size_t i = 0; i < bad.size() && i < 5; ++i) error += "\n  " + bad[i];
        return false;
    }
    return true;
}

void lora_delta(const float* x, int T, int in, const LoraAdapter& a, const float* zeros, float* tA, float* tB, float* y) {
    if (T <= 0 || a.r <= 0 || a.rows <= 0) return;
    sddev::linear_bf16(x, T, a.A, in, a.r, zeros, tA);          /* tA = x A^T */
    sddev::linear_bf16(tA, T, a.B, a.r, a.rows, zeros, tB);     /* tB = tA B^T */
    sddev::add(y, tB, (size_t)T * a.rows);                       /* y += tB */
}

}  // namespace flux2
