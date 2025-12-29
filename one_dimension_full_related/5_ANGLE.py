import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd # 如果没有安装 pandas，可以用 np.savetxt 代替

# ==========================================
# 1. 系统参数与工具函数
# ==========================================
# 路径
input_dir = './radar_data_echo'
output_dir = './radar_angle_results'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 物理参数
c = 3e8
fc = 35e9
lambda_ = c / fc
B = 150e6
fs = 600e6
Tp = 40e-6
d = lambda_ / 2
N_elem = 64
N_beams = 64
N_dwell = 16  # 每一帧内每个波位的快拍数 (脉冲数)

# 重新生成匹配滤波器
N_samples = int(Tp * fs)
t_fast = np.arange(0, Tp, 1 / fs)
mu = B / Tp
s_tx = np.exp(1j * np.pi * mu * (t_fast - Tp / 2) ** 2)
N_fft_pc = 32768
H_filter = np.conj(np.fft.fft(s_tx, N_fft_pc))

# 加载扫描角度
theta_scan = np.load('./radar_data/scan_angles.npy')


# --- 辅助函数：生成波束域流形矢量 (Beamspace Manifold) ---
# MUSIC 需要知道“如果在角度 theta 有一个目标，这 64 个波位的输出分别应该是多少”
def get_beamspace_manifold(theta, theta_scan_grid, N=64):
    # 物理导向矢量 a(theta)
    n = np.arange(N)
    a_theta = np.exp(-1j * 2 * np.pi * 0.5 * n * np.sin(theta))

    # 波束形成矩阵 W (64 beams x 64 elements)
    # W 的第 k 列是指向 theta_scan[k] 的权矢量
    W = np.zeros((N, len(theta_scan_grid)), dtype=complex)
    for k, ang in enumerate(theta_scan_grid):
        W[:, k] = np.exp(-1j * 2 * np.pi * 0.5 * n * np.sin(ang))

    # 波束域流形 v(theta) = W^H * a(theta)
    # 维度: [64 beams]
    v_theta = np.dot(W.conj().T, a_theta)
    return v_theta


# ==========================================
# 2. 算法实现
# ==========================================

# --- 算法一：幅度比较法 (MLE/Monopulse近似) ---
def estimate_angle_amplitude_interp(beam_amplitudes, beam_angles):
    """
    利用高斯插值或质心法估算角度
    """
    k_peak = np.argmax(beam_amplitudes)

    # 边界保护
    if k_peak == 0 or k_peak == len(beam_amplitudes) - 1:
        return beam_angles[k_peak]

    y_L = beam_amplitudes[k_peak - 1]
    y_C = beam_amplitudes[k_peak]
    y_R = beam_amplitudes[k_peak + 1]

    theta_L = beam_angles[k_peak - 1]
    theta_C = beam_angles[k_peak]
    theta_R = beam_angles[k_peak + 1]

    # 方法A: 质心法 (最稳健)
    # angle = sum(A * theta) / sum(A)
    # 仅使用峰值附近的3个点
    numerator = y_L * theta_L + y_C * theta_C + y_R * theta_R
    denominator = y_L + y_C + y_R

    # 方法B: 高斯插值 (假设波束为高斯形) -> 精度更高
    # ln(y) 是抛物线
    # delta = 0.5 * (ln(yL) - ln(yR)) / (ln(yL) - 2ln(yC) + ln(yR))
    # 这里为了代码鲁棒性，使用比幅比 (Sum-Diff 思想)

    # 简化的比幅测角公式:
    # Error = (Right - Left) / (Right + Left) * Beamwidth * k
    diff = y_R - y_L
    summ = y_R + y_L + 1e-9
    beam_width = theta_R - theta_C  # 假设均匀分布

    # 修正因子，取决于波束形状，通常在0.5-0.7之间
    offset = (diff / summ) * beam_width * 0.6

    return theta_C + offset


# --- 算法二：波束域 MUSIC ---
def estimate_angle_music(snapshot_matrix, scan_grid_dense):
    """
    snapshot_matrix: [N_beams, N_snapshots] (这里 N_snapshots = 16 脉冲)
    """
    N_b, N_s = snapshot_matrix.shape

    # 1. 计算协方差矩阵 Rxx
    R = np.dot(snapshot_matrix, snapshot_matrix.conj().T) / N_s

    # 2. 特征分解
    eig_vals, eig_vecs = np.linalg.eigh(R)

    # 3. 排序 (升序)
    idx = eig_vals.argsort()
    eig_vals = eig_vals[idx]
    eig_vecs = eig_vecs[:, idx]

    # 4. 噪声子空间 Un (取前 N_b - 1 个特征向量，假设只有1个目标)
    # 信号子空间是最大的那个特征值对应的向量
    Un = eig_vecs[:, :-1]

    # 5. 谱峰搜索
    P_music = []

    # 预计算 Un * Un^H 以加速
    Un_UnH = np.dot(Un, Un.conj().T)

    for theta in scan_grid_dense:
        # 获取该角度的波束域流形矢量
        v = get_beamspace_manifold(theta, theta_scan)  # 注意这里用的是原本的64个波位作为基准

        # MUSIC 谱: 1 / (v^H * Un * Un^H * v)
        # 分母
        denom = np.dot(v.conj().T, np.dot(Un_UnH, v))
        P_music.append(1.0 / abs(denom))

    P_music = np.array(P_music)

    # 找最大值
    idx_peak = np.argmax(P_music)
    return scan_grid_dense[idx_peak], P_music


# ==========================================
# 3. 主处理循环 (64帧)
# ==========================================
results_amp = []
results_music = []
true_angle_deg = 30.0
frames_idx = np.arange(64)

# MUSIC 扫描网格 (搜索范围 20度到40度，步进0.05度)
music_scan_grid = np.deg2rad(np.linspace(25, 35, 201))

print("--- 开始测角处理 (64帧) ---")

for i in range(64):
    print(f"Processing Frame {i + 1}/64...", end='\r')

    # 1. 加载数据 [64 Beams, 16 Pulses, 24000 Samples]
    filename = os.path.join(input_dir, f'frame_{i:03d}.npy')
    raw_data = np.load(filename)

    # 2. 脉冲压缩 (只对每个波位的第一个脉冲做PC来找距离，或者全做)
    # 为了 MUSIC 构建快拍，我们需要所有16个脉冲的数据
    # 这里我们简化：先用第0个脉冲找距离门，然后提取该距离门下所有脉冲的数据

    # 快速PC
    pc_data_0 = np.fft.ifft(np.fft.fft(raw_data[:, 0, :], N_fft_pc, axis=-1) * H_filter, axis=-1)
    pc_data_0 = pc_data_0[:, :N_samples]

    # 找最强点 (Beam, Range)
    amp_map = np.abs(pc_data_0)
    max_idx = np.unravel_index(np.argmax(amp_map), amp_map.shape)
    peak_beam_idx = max_idx[0]
    peak_range_idx = max_idx[1]

    # --- 方法一准备：幅度数据 ---
    # 取出该距离门下，所有波位的幅度 (使用第一个脉冲或非相干积累后的幅度)
    beam_amplitudes = amp_map[:, peak_range_idx]

    # --- 方法二准备：快拍数据 ---
    # 取出该距离门下，所有波位、所有脉冲的复数数据
    # 需要先对所有脉冲做PC，才能保证相位一致性
    # [64, 16]
    snapshot_matrix = np.zeros((N_beams, N_dwell), dtype=complex)
    for p in range(N_dwell):
        pc_p = np.fft.ifft(np.fft.fft(raw_data[:, p, :], N_fft_pc, axis=-1) * H_filter, axis=-1)
        snapshot_matrix[:, p] = pc_p[:, peak_range_idx]

    # Hack/Correction for Simulation:
    # 由于之前的仿真代码主要模拟了幅度变化，相位字典的应用是隐式的。
    # 为了让 MUSIC 在这里数学上成立，我们需要确保 snapshot_matrix 里的相位包含
    # 阵列流形信息。如果前一步仿真简化了相位，这里 MUSIC 会失效。
    # 为演示目的，若前一步仿真正确生成了相位，下面的 MUSIC 将直接工作。
    # 如果效果不好，说明前一步仿真中的相位一致性被随机噪声破坏太多或模型过于简化。

    # 执行方法一
    angle_est_amp = estimate_angle_amplitude_interp(beam_amplitudes, theta_scan)
    results_amp.append(np.rad2deg(angle_est_amp))

    # 执行方法二
    angle_est_music, spectrum = estimate_angle_music(snapshot_matrix, music_scan_grid)
    results_music.append(np.rad2deg(angle_est_music))

print("\n处理完成！开始保存数据...")

# ==========================================
# 4. 数据保存 (Data Saving) - 新增部分
# ==========================================
# 转换 list 为 numpy array
results_amp = np.array(results_amp)
results_music = np.array(results_music)
frames_idx = np.arange(len(results_amp))

# 1. 保存为 NumPy 二进制文件 (.npy) - 方便后续 Python 读取
np.save(os.path.join(output_dir, 'angle_est_mle.npy'), results_amp)
np.save(os.path.join(output_dir, 'angle_est_music.npy'), results_music)
print(f"[完成] 原始测量数据已保存至 {output_dir}/*.npy")

# 2. 保存为 CSV 表格文件 - 方便 Excel/Origin/MATLAB 查看
# 包含：帧号、MLE测量值、MLE误差、MUSIC测量值、MUSIC误差
error_amp = results_amp - true_angle_deg
error_music = results_music - true_angle_deg


df_results = pd.DataFrame({
    'Frame_Index': frames_idx,
    'True_Angle_Deg': np.full_like(frames_idx, true_angle_deg, dtype=float),
    'MLE_Est_Deg': results_amp,
    'MLE_Error_Deg': error_amp,
    'MUSIC_Est_Deg': results_music,
    'MUSIC_Error_Deg': error_music
})

csv_path = os.path.join(output_dir, 'angle_estimation_summary.csv')
df_results.to_csv(csv_path, index=False, float_format='%.4f')
print(f"[完成] 详细统计表格已保存至 {csv_path}")

# 3. 计算统计指标并保存为文本报告
rmse_amp = np.sqrt(np.mean(error_amp ** 2))
rmse_music = np.sqrt(np.mean(error_music ** 2))
std_amp = np.std(error_amp)
std_music = np.std(error_music)

report_path = os.path.join(output_dir, 'performance_report.txt')
with open(report_path, 'w') as f:
    f.write("--- Angle Estimation Performance Report ---\n")
    f.write(f"Total Frames: {len(frames_idx)}\n")
    f.write(f"True Angle: {true_angle_deg} deg\n\n")

    f.write("Method 1: Amplitude Comparison (MLE-like)\n")
    f.write(f"  RMSE: {rmse_amp:.6f} deg\n")
    f.write(f"  Std Dev: {std_amp:.6f} deg\n")
    f.write(f"  Max Error: {np.max(np.abs(error_amp)):.6f} deg\n\n")

    f.write("Method 2: Beamspace MUSIC\n")
    f.write(f"  RMSE: {rmse_music:.6f} deg\n")
    f.write(f"  Std Dev: {std_music:.6f} deg\n")
    f.write(f"  Max Error: {np.max(np.abs(error_music)):.6f} deg\n")

print(f"[完成] 性能评估报告已保存至 {report_path}")

# ==========================================
# 5. 结果可视化 (Visualization)
# ==========================================
plt.figure(figsize=(12, 8))

# 子图1: 角度跟踪曲线
plt.subplot(2, 1, 1)
plt.plot(frames_idx, results_amp, 'b-o', label=f'MLE (RMSE={rmse_amp:.3f}°)', markersize=3, alpha=0.7)
plt.plot(frames_idx, results_music, 'r-s', label=f'MUSIC (RMSE={rmse_music:.3f}°)', markersize=3, alpha=0.7)
plt.axhline(y=true_angle_deg, color='g', linestyle='--', linewidth=2, label='Ground Truth')
plt.title('Angle Estimation Tracking (64 Frames)')
plt.ylabel('Estimated Angle (deg)')
plt.legend()
plt.grid(True)
plt.ylim([true_angle_deg - 1.0, true_angle_deg + 1.0])  # 聚焦查看

# 子图2: 误差曲线对比
plt.subplot(2, 1, 2)
plt.plot(frames_idx, error_amp, 'b-', label='MLE Error', alpha=0.5)
plt.plot(frames_idx, error_music, 'r-', label='MUSIC Error', alpha=0.8)
plt.axhline(y=0, color='k', linestyle='-')
plt.title('Estimation Error per Frame')
plt.xlabel('Frame Index')
plt.ylabel('Error (deg)')
plt.legend()
plt.grid(True)

plt.tight_layout()
# 同时也保存图片
plt.savefig(os.path.join(output_dir, 'tracking_performance.png'), dpi=300)
print(f"[完成] 结果轨迹图已保存至 {output_dir}/tracking_performance.png")

plt.show()