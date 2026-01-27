import numpy as np
import matplotlib.pyplot as plt
import os
import time

# --- 1. 配置路径与加载参数 ---
load_dir = './radar_sim_data'
pulse_dir = os.path.join(load_dir, 'pulse_compressed')
save_dir = os.path.join(load_dir, 'detection_results')
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

# 加载系统参数
tx_data = np.load(os.path.join(load_dir, 'step1_tx_data.npz'), allow_pickle=True)
Fs = float(tx_data['Fs'])
c = float(tx_data['c'])
L = int(tx_data['L'])

echo_data = np.load(os.path.join(load_dir, 'step2_echo_data.npz'), allow_pickle=True)
sys_params = echo_data['sys_params'].item()
P_pulses = sys_params['P_pulses']
PRI = sys_params['PRI']
targets_truth = echo_data['targets']

# 准备 R-D Map 容器 (L x P)
# 只需要存储最终的能量图，不需要存储原始复数数据，所以内存占用很小
# L=24000, P=64 -> 1.5M floats -> ~6MB
RD_Map = np.zeros((L, P_pulses), dtype=np.float32)

# --- 2. 分块 R-D 处理 (相干累积) ---
chunk_size = 100  # 每次处理100个距离单元 (根据内存调整)
num_chunks = int(np.ceil(L / chunk_size))

print(f"开始 R-D 处理与相干累积...")
print(f"总距离单元: {L}, 分块大小: {chunk_size}, 总块数: {num_chunks}")

t_start = time.time()

# 预先获取所有脉冲文件的路径列表
pulse_files = [os.path.join(pulse_dir, f'pulse_{p:03d}.npy') for p in range(P_pulses)]
# 使用 mmap 模式打开所有文件句柄，避免反复 open/close
# pulse_mmaps[p] 是第 p 个脉冲的数据 (64, 64, 24000)
pulse_mmaps = [np.load(f, mmap_mode='r') for f in pulse_files]

for i in range(num_chunks):
    idx_start = i * chunk_size
    idx_end = min((i + 1) * chunk_size, L)
    current_chunk_len = idx_end - idx_start

    # 1. 加载当前块的数据
    # 维度: (P, N_rx, M_tx, Chunk_Len)
    # 我们需要从64个文件中各读取一小片
    chunk_data = np.zeros((P_pulses, 64, 64, current_chunk_len), dtype=np.complex64)

    for p in range(P_pulses):
        # 切片读取: Rx(all), Tx(all), Range(chunk)
        chunk_data[p] = pulse_mmaps[p][:, :, idx_start:idx_end]

    # 2. 慢时间维 FFT (相干累积)
    # 沿着 axis 0 (Pulse) 做 FFT
    # 结果: (P_doppler, N_rx, M_tx, Chunk_Len)
    chunk_fft = np.fft.fft(chunk_data, axis=0)

    # 3. 计算功率谱并非相干积累 (叠加 Rx 和 Tx 通道)
    # Sum |.|^2 over Rx(1) and Tx(2)
    # 结果: (P_doppler, Chunk_Len)
    chunk_power = np.sum(np.abs(chunk_fft) ** 2, axis=(1, 2))

    # 4. 存入总 R-D Map
    # 转置为 (Chunk_Len, P_doppler) 以符合 RD_Map 定义
    RD_Map[idx_start:idx_end, :] = chunk_power.T

    if (i + 1) % 10 == 0:
        print(f"  已处理 {i + 1}/{num_chunks} 块...")

print(f"R-D Map 生成完毕，耗时 {time.time() - t_start:.1f}s")

# --- 3. 快时间维位置检测 (测距) ---

# A. 生成一维距离像 (在多普勒维取最大值或求和)
# 这里采用“最大值投影”，即取每个距离门上最强多普勒通道的能量
# 这样可以防止速度不同的目标在求和时信噪比降低
Range_Profile = np.max(RD_Map, axis=1)

# B. 粗检测 (寻找局部峰值)
threshold_scale = 5.0  # 简单的门限系数，实际应用可用CFAR
noise_floor = np.median(Range_Profile)
threshold = noise_floor * threshold_scale

# 简单的峰值搜索 (比左右都大，且大于门限)
peaks_indices = []
for l in range(1, L - 1):
    if Range_Profile[l] > threshold:
        if Range_Profile[l] > Range_Profile[l - 1] and Range_Profile[l] > Range_Profile[l + 1]:
            peaks_indices.append(l)

print(f"检测到 {len(peaks_indices)} 个潜在目标点 (粗索引): {peaks_indices}")

# C. 精检测 (抛物线插值)
detected_targets = []

for l_idx in peaks_indices:
    # 取峰值及左右两点 (线性域)
    y0 = Range_Profile[l_idx]
    y_minus = Range_Profile[l_idx - 1]
    y_plus = Range_Profile[l_idx + 1]

    # 转换为对数域(dB)计算可能更稳健，但文档公式是基于包络幅度的(假设高斯/抛物线)。
    # 这里直接使用功率值进行拟合，或者先开根号取幅度。
    # 通常幅度谱(sqrt(power))的顶部更接近抛物线。
    y0_amp = np.sqrt(y0)
    y_m_amp = np.sqrt(y_minus)
    y_p_amp = np.sqrt(y_plus)

    # 抛物线插值公式
    # delta = (y_-1 - y_+1) / (2 * (y_-1 - 2y_0 + y_+1))
    denom = 2 * (y_m_amp - 2 * y0_amp + y_p_amp)
    if denom == 0:
        delta = 0
    else:
        delta = (y_m_amp - y_p_amp) / denom  # 注意公式符号方向，通常是 y-1 - y+1
        # 文档公式[cite: 166]: (y-1 - y+1) / 2(y-1 - 2y0 + y+1)
        # 注意分母通常是负的(因为y0是最大值)，分子根据左右高低决定偏移

    # 限制偏移量在 +/- 0.5 之间
    delta = np.clip(delta, -0.5, 0.5)

    # 计算物理距离
    l_fine = l_idx + delta
    r_fine = l_fine * (c / (2 * Fs))

    # 同时也提取该点的多普勒速度
    # 在该距离索引下，找多普勒最大值索引
    d_idx = np.argmax(RD_Map[l_idx, :])

    # 多普勒解算 [cite: 194]
    # d_idx范围 0 ~ P-1. 0~P/2为正频，P/2~P为负频
    if d_idx < P_pulses / 2:
        v_idx = d_idx
    else:
        v_idx = d_idx - P_pulses

    # v = (idx / (P * PRI)) * (lambda / 2)
    lambda_ = c / (35e9)  # 35GHz
    v_est = (v_idx / (P_pulses * PRI)) * (lambda_ / 2)

    detected_targets.append({
        'range_bin': l_idx,
        'range_fine': r_fine,
        'doppler_idx': d_idx,
        'velocity': v_est,
        'power_db': 10 * np.log10(y0)
    })

# --- 4. 结果展示与保存 ---
print("\n--- 检测结果 ---")
print(f"{'ID':<4} {'Range(m)':<12} {'Vel(m/s)':<12} {'Power(dB)':<10}")
for i, tgt in enumerate(detected_targets):
    print(f"{i + 1:<4} {tgt['range_fine']:.4f}      {tgt['velocity']:.4f}      {tgt['power_db']:.2f}")

# 对比真值
print("\n--- 真值对比 ---")
# 这里的 targets_truth 可能是 object array
if targets_truth.ndim == 0: targets_truth = targets_truth.item()
for tgt in targets_truth:
    print(f"True: Range={tgt['range']}m, Vel={tgt['vel']}m/s")

# 保存结果
np.save(os.path.join(save_dir, 'RD_Map.npy'), RD_Map)
import pandas as pd

df = pd.DataFrame(detected_targets)
df.to_csv(os.path.join(save_dir, 'detected_list.csv'), index=False)

# 绘图: 一维距离像
plt.figure(figsize=(12, 6))
r_axis = np.arange(L) * (c / (2 * Fs))
plt.plot(r_axis, 10 * np.log10(Range_Profile + 1e-10))
plt.xlabel('Range (m)')
plt.ylabel('Power (dB)')
plt.title('Fast-time Range Detection (after Coherent Integration)')
plt.xlim(0, 2000)
plt.grid(True)
# 标记检测点
for tgt in detected_targets:
    plt.plot(tgt['range_fine'], tgt['power_db'], 'rx')
    plt.text(tgt['range_fine'], tgt['power_db'] + 2, f"{tgt['range_fine']:.1f}m", color='red')
plt.show()

# 绘图: R-D Map (局部)
plt.figure(figsize=(10, 8))
# 选取第一个目标的距离附近展示
if len(detected_targets) > 0:
    center_bin = detected_targets[0]['range_bin']
    win = 50
    start = max(0, center_bin - win)
    end = min(L, center_bin + win)

    rd_subset = 10 * np.log10(RD_Map[start:end, :].T + 1e-10)  # 转置: Y轴为多普勒, X轴为距离

    # 调整多普勒轴，将0频移到中间
    rd_subset = np.fft.fftshift(rd_subset, axes=0)

    extent = [r_axis[start], r_axis[end], -P_pulses / 2, P_pulses / 2]

    plt.imshow(rd_subset, aspect='auto', extent=extent, cmap='jet', origin='lower')
    plt.colorbar(label='Power (dB)')
    plt.xlabel('Range (m)')
    plt.ylabel('Doppler Bin (Shifted)')
    plt.title(f'R-D Map Zoom-in (around {r_axis[center_bin]:.1f}m)')
plt.show()