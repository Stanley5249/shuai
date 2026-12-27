// Fused FP32 AdamW + EMA + BF16 working-weight refresh on Wormhole Tensix SFPU.
// Matches `crates/shuai-train/src/optimizer.rs`:
//   g = grad * cut
//   m = m * b1 + g * (1 - b1)
//   v = v * b2 + g * g * (1 - b2)
//   p = p * (1 - rate * decay) - rate * (m * fix1) / (sqrt(v * fix2) + eps)
//   avg = avg * ema_keep + p * (1 - ema_keep)

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {

inline float as_float(uint32_t bits) { return __builtin_bit_cast(float, bits); }

// DST tiles: 0=p, 1=g, 2=m, 3=v, 4=m_hat, 5=v_hat, 6=avg.
inline void moments(uint32_t scale, uint32_t b1, uint32_t c1, uint32_t b2, uint32_t c2, uint32_t fix1, uint32_t fix2) {
    for (int i = 0; i < 32; ++i) {
        sfpi::vFloat g = sfpi::vFloat(sfpi::dst_reg[32]) * as_float(scale);
        sfpi::vFloat m = sfpi::vFloat(sfpi::dst_reg[64]) * as_float(b1) + g * as_float(c1);
        sfpi::dst_reg[64] = m;
        sfpi::dst_reg[128] = m * as_float(fix1);
        sfpi::vFloat v = sfpi::vFloat(sfpi::dst_reg[96]) * as_float(b2) + g * g * as_float(c2);
        sfpi::dst_reg[96] = v;
        sfpi::dst_reg[160] = v * as_float(fix2);
        sfpi::dst_reg++;
    }
}

// DST tile 5 holds r = 1 / (sqrt(v_hat) + eps). Updates tile 0 (p) and tile 6 (avg).
inline void update_and_ema(uint32_t decay_keep, uint32_t rate, uint32_t ema_keep, uint32_t ema_c) {
    for (int i = 0; i < 32; ++i) {
        sfpi::vFloat step = sfpi::vFloat(sfpi::dst_reg[128]) * sfpi::vFloat(sfpi::dst_reg[160]) * as_float(rate);
        sfpi::vFloat p = sfpi::vFloat(sfpi::dst_reg[0]) * as_float(decay_keep) - step;
        sfpi::dst_reg[0] = p;
        sfpi::vFloat avg = sfpi::vFloat(sfpi::dst_reg[192]) * as_float(ema_keep) + p * as_float(ema_c);
        sfpi::dst_reg[192] = avg;
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
#endif

void kernel_main() {
    constexpr uint32_t cb_p = 0, cb_g = 1, cb_m = 2, cb_v = 3, cb_avg = 4;
    constexpr uint32_t cb_out_p = 16, cb_out_m = 17, cb_out_v = 18, cb_out_avg = 19, cb_out_w = 20;

    const uint32_t count = get_arg_val<uint32_t>(1);
    if (count == 0) {
        return;
    }

    // The numbers of the step, with the factor that clips the gradient in front.
    constexpr uint32_t cb_step = 5, numbers = 12;
    cb_wait_front(cb_step, 1);
    uint32_t args[numbers];
    for (uint32_t i = 0; i < numbers; ++i) {
        args[i] = read_tile_value(cb_step, 0, i);
    }
    if (read_tile_value(cb_step, 0, numbers) == 0) {
        return;
    }

    compute_kernel_hw_startup(cb_p, cb_p, cb_out_p);

    const uint32_t in_cbs[5] = {cb_p, cb_g, cb_m, cb_v, cb_avg};
    const uint32_t in_dst[5] = {0, 1, 2, 3, 6};
    const uint32_t fp32_out_cbs[4] = {cb_out_p, cb_out_m, cb_out_v, cb_out_avg};
    const uint32_t fp32_out_dst[4] = {0, 2, 3, 6};

    for (uint32_t tile = 0; tile < count; ++tile) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < 5; ++i) {
            cb_wait_front(in_cbs[i], 1);
            reconfig_data_format_srca(in_cbs[i]);
            copy_init(in_cbs[i]);
            copy_tile(in_cbs[i], 0, in_dst[i]);
            cb_pop_front(in_cbs[i], 1);
        }

        sqrt_tile_init();
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            ::ckernel::sfpu::moments, 0, VectorMode::None,
            args[0], args[1], args[2], args[3], args[4], args[5], args[6])));
        sqrt_tile_init();
        sqrt_tile(5);
        binop_with_scalar_tile_init();
        add_unary_tile(5, args[7]);
        recip_tile_init();
        recip_tile(5);
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            ::ckernel::sfpu::update_and_ema, 0, VectorMode::None,
            args[8], args[9], args[10], args[11])));

        tile_regs_commit();
        tile_regs_wait();

        pack_reconfig_data_format(cb_out_p);
        for (uint32_t i = 0; i < 4; ++i) {
            cb_reserve_back(fp32_out_cbs[i], 1);
            pack_tile(fp32_out_dst[i], fp32_out_cbs[i]);
            cb_push_back(fp32_out_cbs[i], 1);
        }

        pack_reconfig_data_format(cb_out_w);
        cb_reserve_back(cb_out_w, 1);
        pack_tile(0, cb_out_w);
        cb_push_back(cb_out_w, 1);

        tile_regs_release();
    }
}
