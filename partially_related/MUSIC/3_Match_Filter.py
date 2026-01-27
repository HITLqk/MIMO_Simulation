import numpy as np
import os
import time

# --- 1. 配置路径与加载数据 ---
load_dir = './radar_sim_data'
save_dir = os.path.join(load_dir, 'pulse_compressed')
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

# 加载 Step 1 发射数据 (获取正交基底和LFM)
# 这里也建议加上 allow_pickle=True，以防万一
tx_data = np.load(os.path.join(load_dir, 'step1_tx_data.npz'), allow_pickle=True)
S_basis = tx_data['S_basis']  # (64, 24000)
LFM_chirp = tx_data['LFM_chirp']  # (1, 24000)
Fs = float(tx_data['Fs'])
c = float(tx_data['c'])

# 加载 Step 2 回波数据
# [修复点]: 添加 allow_pickle=True 以支持读取字典和列表对象
# [注意]: .npz 文件实际上不支持真正的 mmap_mode 直接映射，但加上不报错，通常对大数组读取有一定缓冲作用
echo_data = np.load(os.path.join(load_dir, 'step2_echo_data.npz'), allow_pickle=True, mmap_mode='r')

# 读取数值型大数组
Raw_Echo = echo_data['Raw_Echo']  # (64, 24000, 64)

# 读取对象型参数 (必须有 allow_pickle=True 才能成功)
sys_params = echo_data['sys_params'].item()
P_pulses = sys_params['P_pulses']
N_rx = sys_params['N_rx']

M_tx = S_basis.shape[0]  # 虚拟发射通道数 64
L = S_basis.shape[1]  # 24000

# --- 2. 准备匹配滤波器 (Reference Signal) ---
print("正在构建匹配滤波器参考信号...")

# 构建参考信号 S_ref = S (+) LFM
# 广播: (64, 24000) * (1, 24000) -> (64, 24000)
S_ref = S_basis * LFM_chirp

# 预计算参考信号的频域共轭 S_ref*(f)
# 这是一个只计算一次的常量，大大加速循环
S_ref_fft = np.fft.fft(S_ref, axis=1)
S_ref_fft_conj = np.conj(S_ref_fft)  # (64, 24000)

# --- 3. 逐脉冲处理与保存 ---
print(f"开始处理 {P_pulses} 个脉冲 (目标存储目录: {save_dir})...")
print("注意: 总数据量较大，请确保有至少 50GB 磁盘空间。")

start_total = time.time()

for p in range(P_pulses):
    t0 = time.time()

    # A. 读取当前脉冲回波 (N_rx, L)
    # 此时才真正从磁盘读取数据到内存
    Y_pulse = Raw_Echo[:, :, p]

    # B. 变换到频域 Y_Rx(f)
    # (64, 24000)
    Y_pulse_fft = np.fft.fft(Y_pulse, axis=1)

    # C. 匹配滤波与通道分离 (频域点乘)
    # 我们需要计算每个 Rx(n) 和每个 Tx_waveform(m) 的相关
    # 维度变换利用广播机制:
    # Y_pulse_fft:  (N_rx, 1, L)  -> (64, 1, 24000)
    # S_ref_fft_conj: (1, M_tx, L) -> (1, 64, 24000)
    # 结果 Z_f:     (N_rx, M_tx, L)

    Z_f = Y_pulse_fft[:, np.newaxis, :] * S_ref_fft_conj[np.newaxis, :, :]

    # D. 变换回时域 (IFFT)
    Z_pulse = np.fft.ifft(Z_f, axis=2)

    # E. 数据压缩与保存
    # 转换为 complex64 (4字节实部+4字节虚部) 以节省空间
    Z_pulse_compressed = Z_pulse.astype(np.complex64)

    file_name = f'pulse_{p:03d}.npy'
    np.save(os.path.join(save_dir, file_name), Z_pulse_compressed)

    dt = time.time() - t0
    # 每5个脉冲打印一次进度，减少刷屏
    if (p + 1) % 5 == 0:
        print(f"  [Pulse {p + 1}/{P_pulses}] 处理完成, 本次耗时: {dt:.2f}s")

total_time = time.time() - start_total
print(f"全部处理完成。总耗时: {total_time:.1f}秒。")

# --- 4. 验证与可视化 (抽取第0个脉冲的结果) ---
print("正在生成验证图...")
# 加载刚刚保存的第0个脉冲
Z0 = np.load(os.path.join(save_dir, 'pulse_000.npy'))  # (64, 64, 24000)

# 非相干积累 (叠加所有收发通道能量)
# sum over Rx(axis 0) and Tx(axis 1)
range_profile = np.sum(np.abs(Z0) ** 2, axis=(0, 1))

# 距离轴转换
r_axis = np.arange(L) * (c / (2 * Fs))

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))
plt.plot(r_axis, 10 * np.log10(range_profile + 1e-10))  # dB scale
plt.xlabel('Distance (m)')
plt.ylabel('Amplitude (dB)')
plt.title('Pulse Compression Result (Pulse 0, Non-coherent Integration)')
plt.grid(True)
plt.xlim(0, 2000)  # 仅展示近距离

# 标记真值
# 注意：targets 也是对象数组，需要正确提取
targets = echo_data['targets']  # 此时是 object 类型 (array of list)
# 如果 targets 是 0-d array (即整个list被包在一个scalar里)，用 .item() 取出 list
if targets.ndim == 0:
    targets = targets.item()

for i, tgt in enumerate(targets):
    plt.axvline(x=tgt['range'], color='r', linestyle='--', alpha=0.6, label=f"Tgt{i + 1}: {tgt['range']}m")
plt.legend()
plt.show()