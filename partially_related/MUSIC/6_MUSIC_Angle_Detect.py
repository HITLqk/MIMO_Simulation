import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd
from scipy.linalg import eigh

# --- 1. 配置路径与加载基础数据 ---
load_dir = './radar_sim_data'
pulse_dir = os.path.join(load_dir, 'pulse_compressed')
save_dir = os.path.join(load_dir, 'angle_results')
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

# 加载数据
tx_data = np.load(os.path.join(load_dir, 'step1_tx_data.npz'), allow_pickle=True)
T_matrix = tx_data['T_matrix']  # (64, 64) 混合矩阵
M_tx = int(tx_data['M'])
c = float(tx_data['c'])
fc = float(tx_data['fc'])
lambda_ = c / fc

echo_data = np.load(os.path.join(load_dir, 'step2_echo_data.npz'), allow_pickle=True)
sys_params = echo_data['sys_params'].item()
N_rx = sys_params['N_rx']
P_pulses = sys_params['P_pulses']

df = pd.read_csv(os.path.join(load_dir, 'detection_results', 'detected_list.csv'))
targets = df.to_dict('records')


# --- 2. 修正后的辅助函数 ---

def get_steering_vector_ula(theta_deg, N, wavelength):
    """标准均匀线阵导向矢量"""
    theta_rad = np.deg2rad(theta_deg)
    # 假设 d = lambda / 2
    d = wavelength / 2
    k = 2 * np.pi / wavelength
    n = np.arange(N).reshape(-1, 1)
    return np.exp(1j * k * d * n * np.sin(theta_rad))


def compute_music_spectrum_fixed(R_xx, T_mat, n_sources=1):
    """
    修正版 MUSIC 算法
    """
    # 1. 特征分解
    eigvals, eigvecs = eigh(R_xx)

    # 2. 提取噪声子空间 (特征值从小到大排序，取前 4096-1 个)
    U_n = eigvecs[:, :-n_sources]

    # 3. 角度扫描
    scan_angles = np.linspace(-60, 60, 241)
    spectrum = []

    # 预计算 Rx 导向矢量部分，减少循环内计算量
    # 这里为了代码清晰，还是写在循环里，速度够用

    for theta in scan_angles:
        # A. 物理导向矢量
        a_t = get_steering_vector_ula(theta, M_tx, lambda_)  # (64, 1)
        a_r = get_steering_vector_ula(theta, N_rx, lambda_)  # (64, 1)

        # B. 修正发射导向矢量 (T_matrix 作用)
        a_t_eff = T_mat.T @ a_t

        # C. [CRITICAL FIX] 虚拟导向矢量顺序修正
        # 数据是 (N_rx, M_tx) 展平的 -> 先变列(Tx) 后变行(Rx)
        # 所以应该是 Rx (kron) Tx_eff
        v_virtual = np.kron(a_r, a_t_eff)  # (4096, 1)

        # D. MUSIC 谱计算
        # Proj = U_n^H * v
        proj = U_n.conj().T @ v_virtual
        denom = np.sum(np.abs(proj) ** 2)

        spectrum.append(1.0 / (denom + 1e-10))

    return scan_angles, 10 * np.log10(np.array(spectrum))


# --- 3. 主处理循环 ---

results = []
plt.figure(figsize=(10, 6))

for idx, tgt in enumerate(targets):
    r_idx = int(tgt['range_bin'])
    print(f"处理目标 {idx + 1}: Range Bin {r_idx}...")

    # A. 提取数据
    snapshots = np.zeros((N_rx * M_tx, P_pulses), dtype=complex)
    for p in range(P_pulses):
        f_path = os.path.join(pulse_dir, f'pulse_{p:03d}.npy')
        data_cube = np.load(f_path, mmap_mode='r')
        slice_data = data_cube[:, :, r_idx]  # (N_rx, M_tx)

        # 展平: 确保和 kron 顺序一致
        # reshape(-1) 默认是 C-order (Row-major): Rx0_Tx0, Rx0_Tx1...
        snapshots[:, p] = slice_data.reshape(-1)

    # B. 计算协方差 R_xx
    # 增加一点对角加载，平滑谱线
    R_xx = (snapshots @ snapshots.conj().T) / P_pulses
    R_xx = R_xx + 1e-6 * np.eye(R_xx.shape[0])  # Diagonal Loading

    # C. MUSIC
    angles, spec = compute_music_spectrum_fixed(R_xx, T_matrix)

    # D. 找峰值
    peak_idx = np.argmax(spec)
    est_angle = angles[peak_idx]

    print(f"  -> 估计角度: {est_angle:.2f}°")

    # 归一化谱图以便绘图对比
    spec_norm = spec - np.max(spec)
    plt.plot(angles, spec_norm, label=f"Range {tgt['range_fine']:.0f}m (Est: {est_angle:.1f}°)", linewidth=2)

plt.xlabel('Angle (deg)')
plt.ylabel('Normalized Spatial Spectrum (dB)')
plt.title('MIMO MUSIC Spectrum (Corrected Kronecker Order)')
plt.grid(True)
plt.legend()
plt.axvline(x=-30, color='k', linestyle='--', alpha=0.3, label='Truth')
plt.axvline(x=15, color='k', linestyle='--', alpha=0.3)
plt.axvline(x=50, color='k', linestyle='--', alpha=0.3)

save_path = os.path.join(save_dir, 'music_spectrum_fixed.png')
plt.savefig(save_path)
plt.show()
print(f"修正后的结果已保存: {save_path}")