import numpy as np
import os
import scipy.fft


def regenerate_echoes_and_compress():
    print("=== 2. 重新生成回波并进行脉冲压缩 ===")

    # 1. 加载修正后的发射数据
    tx_path = 'output/transmit_data_chirp_0.npy'
    if not os.path.exists(tx_path):
        raise FileNotFoundError("找不到发射数据，请确保已运行 Step1_Fix_Transmit.py")

    tx_data = np.load(tx_path, allow_pickle=True).item()
    Y_tx = tx_data['Y']  # (64, 24000)
    S = tx_data['S']  # (64, 24000)
    LFM = tx_data['LFM_ref']  # (24000,)

    # 参数配置
    c = 3e8;
    fc = 35e9;
    lambda_ = c / fc
    Fs = 600e6;
    PRI = 60e-6;
    num_chirps = 64
    M = 64;
    d = lambda_ / 2
    L = Y_tx.shape[1]

    # 目标真值
    targets = [
        {'angle': -30, 'range': 500, 'vel': 10, 'rcs': 1.0},
        {'angle': 15, 'range': 1000, 'vel': 20, 'rcs': 0.8},
        {'angle': 50, 'range': 700, 'vel': 30, 'rcs': 1.2}
    ]

    # 准备输出目录
    out_dir = 'output/pulse_compressed'
    if not os.path.exists(out_dir): os.makedirs(out_dir)

    # 准备匹配滤波器 (频域)
    # S_ref = S * LFM
    S_ref = S * LFM[np.newaxis, :]
    S_ref_fft_conj = np.conj(scipy.fft.fft(S_ref, axis=1))  # (64, L)

    print(f"开始生成 {num_chirps} 个脉冲的回波并压缩...")

    # 辅助函数: 导向矢量
    def get_steer_vec(theta):
        n = np.arange(M).reshape(-1, 1)
        return np.exp(1j * 2 * np.pi * 0.5 * np.sin(np.deg2rad(theta)) * n)

    # 预计算目标的导向矢量
    target_steers = []
    for tgt in targets:
        a = get_steer_vec(tgt['angle'])
        target_steers.append(a)

    # --- 逐脉冲循环 ---
    for p in range(num_chirps):
        t_slow = p * PRI

        # 初始化接收频域信号 (Nr, L)
        # 为了加速，我们在频域直接合成回波 (近似)，或者时域合成再变频域
        # 这里用时域合成更物理真实
        Rx_pulse = np.zeros((M, L), dtype=np.complex64)

        for i, tgt in enumerate(targets):
            # 状态更新
            r_t = tgt['range'] - tgt['vel'] * t_slow
            tau = 2 * r_t / c
            delay_idx = int(round(tau * Fs))

            if 0 <= delay_idx < L:
                # 多普勒
                fd = 2 * tgt['vel'] / lambda_
                dop_phase = np.exp(1j * 2 * np.pi * fd * t_slow)

                # MIMO 回波模型:
                # Rx = beta * a_r * (a_t^T * Y_tx(t-tau))

                # 1. 发射波束形成 (标量信号)
                # (1, M) @ (M, L) -> (1, L)
                sig_tx = target_steers[i].T @ Y_tx

                # 2. 延时
                sig_delayed = np.zeros_like(sig_tx)
                sig_delayed[:, delay_idx:] = sig_tx[:, :L - delay_idx]

                # 3. 接收阵列响应
                # (M, 1) @ (1, L) -> (M, L)
                echo = (tgt['rcs'] * dop_phase) * (target_steers[i] @ sig_delayed)

                Rx_pulse += echo

        # --- 脉冲压缩 ---
        # Rx_fft: (Nr, L)
        Rx_fft = scipy.fft.fft(Rx_pulse, axis=1)

        # 匹配滤波 & 通道分离
        # Output: (Nr, M, L)
        # Rx (Nr, 1, L) * Ref (1, M, L)
        compressed_fft = Rx_fft[:, np.newaxis, :] * S_ref_fft_conj[np.newaxis, :, :]
        compressed_time = scipy.fft.ifft(compressed_fft, axis=2).astype(np.complex64)

        # 保存
        np.save(os.path.join(out_dir, f'pulse_{p:03d}.npy'), compressed_time)

        if (p + 1) % 10 == 0: print(f"  进度: {p + 1}/{num_chirps}")

    print("回波生成与压缩完成。")


if __name__ == "__main__":
    regenerate_echoes_and_compress()