import numpy as np
import matplotlib.pyplot as plt
import os
import scipy.linalg as la


def run_music_estimation():
    print("=== 3. 执行 MUSIC 超分辨测角 ===")

    # 1. 加载 T 矩阵
    tx_data = np.load('output/transmit_data_chirp_0.npy', allow_pickle=True).item()
    T = tx_data['T']

    # 参数
    M = 64;
    c = 3e8;
    Fs = 600e6
    lambda_ = c / 35e9;
    d = lambda_ / 2

    # 目标真实距离 (用于寻找 Range Bin)
    target_ranges = {
        'Target -30deg': 500,
        'Target 15deg': 1000,
        'Target 50deg': 700
    }

    # 2. 确定目标的精确 Range Bin
    # 读取第一个脉冲的非相干积累结果来定位
    print("正在定位目标距离单元...")
    pulse_0 = np.load('output/pulse_compressed/pulse_000.npy')  # (64, 64, L)
    power_profile = np.sum(np.abs(pulse_0) ** 2, axis=(0, 1))

    target_bins = {}
    for name, r in target_ranges.items():
        theoretical_idx = int(r * 2 * Fs / c)
        # 在理论值附近 +/- 10 个点搜索峰值
        search_range = slice(theoretical_idx - 10, theoretical_idx + 10)
        local_peak = np.argmax(power_profile[search_range])
        true_idx = theoretical_idx - 10 + local_peak
        target_bins[name] = true_idx
        print(f"  {name}: 距离 {r}m -> 索引 {true_idx}")

    # 3. 提取快拍数据 (Snapshots)
    # X: (4096, P)
    num_pulses = 64
    snapshots = {k: np.zeros((4096, num_pulses), dtype=np.complex64) for k in target_bins}

    print("读取快拍数据...")
    for p in range(num_pulses):
        data = np.load(f'output/pulse_compressed/pulse_{p:03d}.npy')
        data_flat = data.reshape(4096, -1)
        for name, idx in target_bins.items():
            snapshots[name][:, p] = data_flat[:, idx]

    # 4. 预计算虚拟流型 (Virtual Manifold)
    print("构建虚拟阵列流型库 (耗时操作)...")
    scan_angle = np.linspace(-60, 60, 1201)  # 0.1度精度
    N_scan = len(scan_angle)

    # 物理导向矢量 A_phy: (M, N_scan)
    n_vec = np.arange(M).reshape(-1, 1)
    # phase = 2*pi * 0.5 * sin(theta) * n
    phases = 1j * np.pi * np.sin(np.deg2rad(scan_angle)) * n_vec
    A_phy = np.exp(phases)

    # 虚拟导向矢量 V_virt = (T.T @ a_t) kron a_r
    # 1. 等效发射: A_tx_eq = T.T @ A_phy
    A_tx_eq = T.T @ A_phy

    # 2. Kronecker Product (优化内存版)
    # 不需要显式生成 (4096, 1201) 的大矩阵，我们在后面算投影时分块做
    # 或者直接生成，4096*1201*16bytes ≈ 75MB，很小，可以直接生成
    V_virt = np.zeros((4096, N_scan), dtype=np.complex128)
    for i in range(N_scan):
        vec = np.kron(A_tx_eq[:, i], A_phy[:, i])
        V_virt[:, i] = vec

    # 5. MUSIC 谱估计
    plt.figure(figsize=(10, 10))

    for i, (name, X) in enumerate(snapshots.items()):
        # Covariance Matrix
        R = (X @ X.conj().T) / num_pulses

        # Eig Decomposition
        eigvals, eigvecs = la.eigh(R)

        # Noise Subspace (取前 4096-1 个特征向量)
        # 信号子空间=1 (单目标)
        Un = eigvecs[:, :-1]

        # MUSIC Spectrum: P = 1 / |Un^H * v|^2
        # Project = Un^H @ V_virt
        # 为了速度，使用矩阵乘法
        Project = Un.conj().T @ V_virt
        Denom = np.sum(np.abs(Project) ** 2, axis=0)
        P_music = 10 * np.log10(1.0 / (Denom + 1e-15))

        # Normalize
        P_music -= np.max(P_music)

        # Plot
        plt.subplot(3, 1, i + 1)
        plt.plot(scan_angle, P_music)
        plt.title(f'MUSIC Spectrum: {name}')
        plt.grid(True);
        plt.ylabel('Power (dB)')

        # Find Peak
        peak_idx = np.argmax(P_music)
        print(f"  {name} 估计角度: {scan_angle[peak_idx]:.2f}°")
        plt.axvline(scan_angle[peak_idx], color='r', linestyle='--')
        plt.text(scan_angle[peak_idx] + 2, -5, f"{scan_angle[peak_idx]:.1f}°", color='r')

    plt.xlabel('Angle (deg)')
    plt.tight_layout()
    plt.savefig('output/music_final_result.png')
    print("完成！结果已保存至 output/music_final_result.png")
    plt.show()


if __name__ == "__main__":
    run_music_estimation()