import numpy as np
import os
import json
import time
import matplotlib.pyplot as plt


def process_step2_range_fft():
    # ==========================================
    # 1. 路径与配置
    # ==========================================
    input_dir = './radar_sim_data/step1_dbf'
    output_dir = './radar_sim_data/step2_range_fft'
    config_path = './radar_sim_data/tx_signals/radar_config.json'

    if not os.path.exists(config_path):
        print("错误：找不到配置文件。")
        return

    os.makedirs(output_dir, exist_ok=True)

    with open(config_path, 'r') as f:
        config = json.load(f)

    # 提取参数
    Ns = config['Ns']
    B = config['B']
    Tp = config['Tp']
    Fs = config['Fs']
    c = config['c']
    num_bursts = config['num_bursts']

    print(f"--- 开始步骤2: Dechirp 与 Range FFT ---")
    print(f"输入目录: {input_dir}")
    print(f"输出目录: {output_dir}")

    # ==========================================
    # 2. 构造参考信号 (Reference Chirp)
    # ==========================================
    # s(t) = exp(j * pi * gamma * t^2)
    t = np.linspace(0, Tp, Ns, endpoint=False)
    gamma = B / Tp
    ref_chirp = np.exp(1j * np.pi * gamma * (t ** 2))

    # Dechirp 需要乘以共轭 s*(t)
    ref_chirp_conj = np.conj(ref_chirp)

    # ==========================================
    # 3. 循环处理
    # ==========================================
    for b in range(num_bursts):
        t0 = time.time()

        # 3.1 加载 Step 1 的结果
        # 维度: [Ny=4, Frame=256, Chirp=4, Sample=3000]
        input_file = os.path.join(input_dir, f'burst_{b:02d}_dbf.npy')

        if not os.path.exists(input_file):
            continue

        data_step1 = np.load(input_file)

        # 3.2 Dechirp (去斜/混频)
        # 利用广播: [4, 256, 4, 3000] * [3000]
        # 结果是差拍信号 (Beat Signal)
        data_beat = data_step1 * ref_chirp_conj

        # 3.3 Range FFT
        # 对最后一个维度 (Sample) 做 FFT
        data_range = np.fft.fft(data_beat, axis=-1)

        # 3.4 保存结果
        output_file = os.path.join(output_dir, f'burst_{b:02d}_range_fft.npy')
        np.save(output_file, data_range)

        elapsed = time.time() - t0
        print(f"Burst {b:02d}: 完成 Dechirp + FFT -> Shape {data_range.shape}, 耗时 {elapsed:.2f}s")

        # ==========================================
        # 4. 可视化检查 (仅第一个 Burst)
        # ==========================================
        if b == 8:  # 选中间的Burst看看
            print("\n[可视化检查 Burst 8]")
            # 取平均幅度谱查看距离峰值
            # data_range shape: (4, 256, 4, 3000)
            avg_spectrum = np.mean(np.abs(data_range), axis=(0, 1, 2))

            # 计算距离轴 (Dechirp 后的频率对应关系)
            # f_beat = gamma * tau = (B/Tp) * (2R/c)
            # f_bin = k * Fs / Ns
            # => R = (c * Tp * Fs * k) / (2 * B * Ns)
            freq_bins = np.arange(Ns)
            range_axis = (c * Tp * Fs * freq_bins) / (2 * B * Ns)

            # 考虑前面代码引入的 Gate Start Time (波门延迟)
            # 真实距离 R_true = R_fft + R_gate
            # 这里我们先画相对距离，重点看是否有尖峰

            peak_idx = np.argmax(avg_spectrum)
            peak_range = range_axis[peak_idx]

            # 读取 Ground Truth 中的 Gate Start 来修正显示
            gt_path = './radar_sim_data/rx_signals/ground_truth.json'
            gate_offset = 0
            if os.path.exists(gt_path):
                with open(gt_path, 'r') as f:
                    gt = json.load(f)
                    gate_offset = gt['Gate_Start'] * c / 2

            final_r = peak_range + gate_offset

            print(f"  检测到峰值索引: {peak_idx}")
            print(f"  计算目标距离: {final_r:.2f} m (Ground Truth: 1000m)")

            plt.figure(figsize=(10, 5))
            plt.plot(range_axis + gate_offset, 20 * np.log10(avg_spectrum + 1e-9))
            plt.title(f"Range Profile (Burst {b}) - Dechirp Processing")
            plt.xlabel("Distance (m)")
            plt.ylabel("Amplitude (dB)")
            plt.grid(True)
            plt.axvline(1000, color='r', linestyle='--', label='Target 1000m')
            plt.legend()
            # 保存图片以便查看，不阻塞流程
            plt.savefig(os.path.join(output_dir, 'check_range_profile.png'))
            plt.close()
            print("  [Info] 距离维波形图已保存为 check_range_profile.png")

    print("\n[Success] 步骤2完成。数据已保存。")


if __name__ == "__main__":
    process_step2_range_fft()