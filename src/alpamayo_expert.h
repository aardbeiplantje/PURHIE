/* Alpamayo 2 Super's action expert on the device (see alpamayo2/src/alpamayo2_super/models/expert.py and models/action_in_proj.py,
 * and alpamayo2_super.py's step_fn): one flow-matching step, the velocity v at the action x and the flow time t, from the expert's
 * weights (BF16, read in place from the checkpoint's shards) and the backbone's KV cache (the prefix, P positions of 8 KV heads of
 * 128, FP32). The expert's own 64 tokens attend to the prefix and to each other (non-causal); their keys and values are added to
 * the cache's rows after the prefix for each step. Stage 2 of the port: the reference is tools/alpamayo2/expert_ref.py.
 *
 * The host computes the small per-step vectors (the Fourier features of the action and the timestep, 64 x 60 values); everything
 * else is on the device. The sampler (FlowMatching._euler: x ~ N(0, 1), 10 Euler steps) is the caller's. */
#ifndef ALPAMAYO_EXPERT_H
#define ALPAMAYO_EXPERT_H

#include "zimage_dit.h"

#include <vector>

namespace alpamayo {

const int NA = 64;  /* the waypoints: the expert's tokens and the action's rows */

class Expert {
public:
    Expert() = default;
    ~Expert();
    Expert(const Expert&) = delete;
    Expert& operator=(const Expert&) = delete;

    /* The expert's tensors ("expert.*") are looked up in the shards (their device registration is the caller's: register_device).
     * P: the prefix length; kp, vp: the backbone's keys and values, FP32 [layer][P][8][128] (the row layout of the cache). Returns false
     * (with a message on stderr) when a tensor is missing or of the wrong shape, or on a device error.
     * rope_delta: the M-RoPE delta of the prompt (mrope_positions: its max position + 1 - length; 0 for text only): the expert's
     * rows are at positions P + rope_delta + t, as alpamayo2_super's build_expert_pos_ids_and_attn_mask */
    bool load(const std::vector<const zimage::SafeTensors*>& files, int P, const float* kp, const float* vp, int rope_delta = 0);

    /* one flow step: x [64][2] (the action), t (the flow time), v [64][2] out (the velocity) */
    bool step(const float* x, float t, float* v);

    /* the expert's input embeddings for (x, t): [64][1536] out (the action input projection; the check of its stage) */
    bool embed(const float* x, float t, float* e);

    int prefix() const { return P_; }

    /* the seconds the steps have spent in the attention (each call synchronised the device) */
    double attention_seconds() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
    int P_ = 0;
};

}  // namespace alpamayo

#endif /* ALPAMAYO_EXPERT_H */
