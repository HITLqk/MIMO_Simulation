import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd

# --- 1. 加载数据 ---
load_dir = './radar_sim_data'
save_dir = os.path.join(load_dir, 'detection_results')

# 加载 R-D Map (L x P) -> (24000 x 64)
rd_map_path = os.path.join(save_dir, 'RD_Map.npy')
if not os.path.exists(rd_map_path):
    raise FileNotFoundError("未找到 RD_Map.npy，请先运行 step4_detection.py")

RD_Map = np.load(rd_map_path)

# 加载检测列表 (如果存在) 或使用真值
csv_path = os.path.join(save_dir, 'detected_list.csv')
if os.path.exists(csv_path):
    df = pd.read_csv(csv_path)
    targets = df.to_dict('records')
else:
    # 如果没有检测文件，使用默认的真值位置进行可视化
    print("未找到检测列表，使用默认真值位置。")
    targets = [
        {'range_fine': 500.0, 'velocity': 10.0},
        {'range_fine': 700.0, 'velocity': 30.0},
        {'range_fine': 1000.0, 'velocity': 20.0}
    ]

# 加载系统参数以计算坐标轴
tx_data = np.load(os.path.join(load_dir, 'step1_tx_data.npz'), allow_pickle=True)
Fs = float(tx_data['Fs'])
c = float(tx_data['c'])
L = int(tx_data['L'])
echo_data = np.load(os.path.join(load_dir, 'step2_echo_data.npz'), allow_pickle=True)
sys_params = echo_data['sys_params'].item()
P_pulses = sys_params['P_pulses']
PRI = sys_params['PRI']
lambda_ = c / 35e9

# --- 2. 绘图配置 ---
# 定义可视化窗口大小
range_win_m = 10.0  # 距离窗口 +/- 10米
doppler_win_bins = 8  # 多普勒窗口 +/- 8个点

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
plt.subplots_adjust(wspace=0.3)

# 转换 R-D Map 到 dB
# 注意：为了防止对数负无穷，加一个小量
RD_Map_dB = 10 * np.log10(RD_Map + 1e-10)

# 坐标轴计算辅助
r_axis = np.arange(L) * (c / (2 * Fs))
# 多普勒轴 (m/s)
v_axis = np.fft.fftshift(np.fft.fftfreq(P_pulses, d=PRI)) * (lambda_ / 2)

for i, tgt in enumerate(targets):
    ax = axes[i]

    # 获取目标中心
    center_r = tgt['range_fine']

    # 找到对应的索引
    idx_r = int(np.round(center_r / (c / (2 * Fs))))

    # 确定绘图切片范围
    # 距离维
    samples_win = int(np.round(range_win_m / (c / (2 * Fs))))
    r_start = max(0, idx_r - samples_win)
    r_end = min(L, idx_r + samples_win)

    # 提取局部数据 (Range x Doppler)
    # 注意：RD_Map 的形状是 (Range, Doppler)
    # 我们需要先对 Doppler 维进行 fftshift，使其 0 频居中
    local_data = RD_Map_dB[r_start:r_end, :]
    local_data_shifted = np.fft.fftshift(local_data, axes=1)

    # 在 shift 后的数据中找多普勒峰值
    # 为了精确定位，我们在局部区域找最大值
    peak_val = np.max(local_data_shifted)
    peak_idx = np.unravel_index(np.argmax(local_data_shifted), local_data_shifted.shape)

    # 确定多普勒切片范围 (围绕峰值)
    d_center = peak_idx[1]
    d_start = max(0, d_center - doppler_win_bins)
    d_end = min(P_pulses, d_center + doppler_win_bins)

    # 最终切片
    plot_data = local_data_shifted[:, d_start:d_end]

    # 动态范围设置 (关键！)
    # 只显示峰值向下 25dB 的范围，隐藏旁瓣噪声
    vmin = peak_val - 25
    vmax = peak_val

    # 坐标轴 Extent
    extent = [
        v_axis[d_start], v_axis[d_end - 1],  # X轴: 速度 (m/s) - 注意这里为了习惯，把速度放X轴还是Y轴？
        # 通常 R-D图 X是距离，Y是速度。这里为了跟 imshow 对应:
        # imshow 默认 input[row, col]. row对应Y(距离), col对应X(速度)
        r_axis[r_start], r_axis[r_end]
    ]

    # 这里的 plot_data 是 (Range_Slice, Doppler_Slice)
    # 为了符合常理 (X: Range, Y: Velocity)，我们需要转置
    # Transpose -> (Doppler, Range)
    im = ax.imshow(plot_data.T, aspect='auto', cmap='jet', origin='lower',
                   extent=[r_axis[r_start], r_axis[r_end], v_axis[d_start], v_axis[d_end - 1]],
                   vmin=vmin, vmax=vmax)

    ax.set_title(f"Target {i + 1}\nRange: {center_r:.1f}m | Peak: {peak_val:.1f}dB", fontsize=12, fontweight='bold')
    ax.set_xlabel("Range (m)")
    ax.set_ylabel("Velocity (m/s)")
    ax.grid(True, linestyle='--', alpha=0.5)

    # 标记十字丝
    ax.axvline(x=center_r, color='white', linestyle=':', alpha=0.8)
    # ax.axhline(y=tgt['velocity'], color='white', linestyle=':', alpha=0.8) # 如果有真值可以用这个

    fig.colorbar(im, ax=ax, label='Power (dB)')

plt.suptitle("High-Resolution Zoom-in of Detected Targets (Dynamic Range Adjusted)", fontsize=16)
plt.show()