import numpy as np
import scipy.linalg as la
import matplotlib.pyplot as plt
import os


def fix_transmit_waveform():
    print("=== 1. 重新设计发射波形与混合矩阵 T (修正内存版) ===")

    # 参数
    M = 64
    d_lambda = 0.5  # d/lambda

    # 目标角度
    thetas = [-30, 15, 50]
    beam_width = 2.0

    # 1. 构建理想协方差矩阵 R
    scan_angle = np.linspace(-90, 90, 1000)

    # 构建导向矢量库
    n = np.arange(M).reshape(-1, 1)
    # 相位 = 2*pi * 0.5 * sin(theta) * n
    A_scan = np.exp(1j * 2 * np.pi * d_lambda * np.sin(np.deg2rad(scan_angle)) * n)

    # 构建功率谱 P_d
    P_d = np.zeros(1000) + 0.001  # 底噪
    for theta in thetas:
        idx = np.abs(scan_angle - theta) < (beam_width / 2)
        P_d[idx] = 1.0

        # 计算 R
    R_ideal = (A_scan * P_d) @ A_scan.conj().T
    R_ideal /= np.max(np.abs(R_ideal))

    # 2. 生成混合矩阵 T
    try:
        R_loaded = R_ideal + 1e-6 * np.eye(M)
        T = la.cholesky(R_loaded, lower=True)
    except la.LinAlgError:
        print("Cholesky失败，尝试特征分解...")
        w, v = la.eigh(R_ideal)
        w[w < 0] = 0
        T = v @ np.diag(np.sqrt(w))

    print("混合矩阵 T 生成成功。")

    # 3. 验证 T
    R_synth = T @ T.conj().T
    pat_synth = []
    for i in range(len(scan_angle)):
        a = A_scan[:, i:i + 1]
        p = a.conj().T @ R_synth @ a
        pat_synth.append(np.abs(p.item()))

    pat_synth = 10 * np.log10(np.array(pat_synth) / np.max(pat_synth))

    plt.figure(figsize=(10, 5))
    plt.plot(scan_angle, pat_synth)
    plt.title('Corrected Transmit Beampattern')
    plt.grid(True)
    plt.ylim(-40, 0)
    for theta in thetas:
        plt.axvline(theta, color='r', linestyle='--')

    if not os.path.exists('output'): os.makedirs('output')
    plt.savefig('output/debug_tx_pattern.png')
    print("发射方向图验证已保存至 output/debug_tx_pattern.png")

    # 4. 生成正交波形 (关键修正: mode='economic')
    L = 24000
    S_raw = (np.random.randn(M, L) + 1j * np.random.randn(M, L)) / np.sqrt(2)

    # 使用经济模式 QR 分解，避免内存溢出
    # S_raw.T shape: (24000, 64) -> Q shape: (24000, 64)
    Q, _ = la.qr(S_raw.T, mode='economic')

    # S shape: (64, 24000)
    S = Q.T * np.sqrt(L)

    # 混合
    Y = T @ S

    # LFM
    B = 150e6;
    Tp = 40e-6
    t = np.linspace(-Tp / 2, Tp / 2, L)
    lfm = np.exp(1j * np.pi * (B / Tp) * t ** 2)
    Y = Y * lfm[np.newaxis, :]

    np.save('output/transmit_data_chirp_0.npy', {'Y': Y, 'T': T, 'S': S, 'LFM_ref': lfm})
    print("发射数据已更新保存。")


if __name__ == "__main__":
    fix_transmit_waveform()