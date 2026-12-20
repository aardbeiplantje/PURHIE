/* FLUX.2 dev's LoRA plan (src/flux2_lora.h) on the real files: every module of the LoRA maps to a dev tensor of the right shape.
 * Usage: flux2_lora_plan_verify <lora.safetensors> <dev.safetensors>. Exit 0 when the plan is complete and consistent. */
#include "flux2_lora.h"

#include <cstdio>
#include <map>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 3) { fprintf(stderr, "usage: %s <lora.safetensors> <dev.safetensors>\n", argv[0]); return 2; }
    zimage::SafeTensors lora(argv[1]);
    zimage::SafeTensors dit(argv[2]);
    if (!lora.ok() || !dit.ok()) { fprintf(stderr, "cannot map the files: %s %s\n", lora.error().c_str(), dit.error().c_str()); return 2; }

    std::vector<flux2::LoraTarget> plan;
    std::string error;
    const size_t modules = flux2::lora_modules(lora).size();
    if (!flux2::lora_plan(lora, dit, plan, error)) {
        printf("FAIL: %s\n", error.c_str());
        return 1;
    }

    size_t bfl = 0, sliced = 0, ranks = 0;
    std::map<std::string, int> slices;   /* dev tensor -> the slices a LoRA writes into it */
    std::map<std::string, int> whole;    /* dev tensor -> the whole-tensor targets */
    size_t rank = 0;
    for (const flux2::LoraTarget& t : plan) {
        if (t.slice) { ++sliced; slices[t.weight]++; } else { ++bfl; whole[t.weight]++; }
        if (rank == 0) rank = t.rank;
        if (t.rank != rank) ++ranks;
    }
    int bad = 0;
    for (const auto& kv : whole) if (kv.second != 1) { printf("FAIL: %s has %d whole-tensor targets\n", kv.first.c_str(), kv.second); ++bad; }
    for (const auto& kv : slices) if (kv.second != 1 && kv.second != 3) { printf("FAIL: %s has %d slices\n", kv.first.c_str(), kv.second); ++bad; }
    for (const auto& kv : slices) if (whole.count(kv.first)) { printf("FAIL: %s is both sliced and whole\n", kv.first.c_str()); ++bad; }

    printf("modules %zu: mapped %zu (whole-weight %zu: BFL names and the diffusers output projections; row slices %zu: q/k/v in dev's fused qkv), rank %zu%s\n",
           modules, plan.size(), bfl, sliced, rank, ranks ? " (ranks differ!)" : "");
    printf("dev tensors written: %zu whole, %zu with slices\n", whole.size(), slices.size());
    if (ranks) ++bad;
    if (plan.size() != modules) { printf("FAIL: %zu of %zu modules mapped\n", plan.size(), modules); ++bad; }
    printf(bad ? "FAIL\n" : "OK\n");
    return bad ? 1 : 0;
}
