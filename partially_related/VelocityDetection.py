import numpy as np
import matplotlib.pyplot as plt
import os
import scipy.fft


class DopplerProcessor:
    def __init__(self):
        # 物理参数
        self.c = 3e8
        self.fc = 35e9
        self.lambda_ = self.c / self.fc
        self.Fs = 600e6
        self.PRI = 60e-6
        self.num_chirps = 64
        self.input_dir = 'output/pulse_compressed'

        # 自动获取快时间长度 L
        temp = np.load(os.path.join(self.input_dir, 'pulse_000.npy'))
        self.L = temp.shape[2]
        self.M_total = temp.shape[0] * temp.shape[1]  # 4096

        # 上一步检测到的距离索引 (模拟从上一流程获取，或重新检测)
        # 这里为了演示，我们使用上一轮检测出的近似索引
        # 对应 500m, 700m, 1000m
        # Index = Range * 2 * Fs / c
        # 500m -> 2000, 700m -> 2800, 1000m -> 4000
        self.target_indices = [2000, 2800, 4000]

    def generate_single_channel_rd_map(self):
        """
        方法 A: 生成单通道 RD 图 (用于全局可视化)
        只取第0个接收阵元和第0个发射波形，快速生成态势图
        """
        print("正在生成全局 RD 图 (基于首个虚拟通道)...")

        # 容器: [快时间 L, 慢时间 P]
        slow_time_matrix = np.zeros((self.L, self.num_chirps), dtype=np.complex64)

        # 逐脉冲读取
        for p in range(self.num_chirps):
            file_path = os.path.join(self.input_dir, f'pulse_{p:03d}.npy')
            data = np.load(file_path)  # (Nr, M, L)

            # 只取第一个物理通道(0) 和 第一个虚拟发射通道(0)
            # data[0, 0, :]
            slow_time_matrix[:, p] = data[0, 0, :]

        # 慢时间维 FFT (Doppler FFT)
        # 加上汉宁窗抑制旁瓣
        window = np.hanning(self.num_chirps)
        rd_complex = scipy.fft.fftshift(
            scipy.fft.fft(slow_time_matrix * window[np.newaxis, :], axis=1),
            axes=1
        )

        # 取模值转 dB
        rd_map_db = 20 * np.log10(np.abs(rd_complex) + 1e-15)
        rd_map_db -= np.max(rd_map_db)  # 归一化

        return rd_map_db

    def precise_velocity_estimation(self):
        """
        方法 B: 目标导向的精确测速
        针对检测到的距离点，提取所有4096个通道的数据进行积累测速
        """
        print("正在对目标距离点进行全通道精确测速...")

        results = []

        # 1. 准备数据容器: [目标数, 4096通道, 64脉冲]
        # 为了节省IO，我们需要遍历文件一次，填入所有目标的慢时间数据
        targets_slow_time = np.zeros((len(self.target_indices), self.M_total, self.num_chirps), dtype=np.complex64)

        for p in range(self.num_chirps):
            file_path = os.path.join(self.input_dir, f'pulse_{p:03d}.npy')
            data = np.load(file_path)  # (64, 64, L)

            # Flatten 空间维度 (64,64) -> (4096)
            data_flat = data.reshape(self.M_total, self.L)

            for i, idx in enumerate(self.target_indices):
                # 容错: 在峰值附近取3点平均或直接取峰值
                # 这里直接取峰值点
                targets_slow_time[i, :, p] = data_flat[:, idx]

            if (p + 1) % 10 == 0: print(f"  读取进度: {p + 1}/{self.num_chirps}")

        # 2. 对每个目标进行处理
        for i, idx in enumerate(self.target_indices):
            # 获取该目标的慢时间数据: (4096, 64)
            signal_block = targets_slow_time[i]

            # FFT
            fft_data = scipy.fft.fftshift(scipy.fft.fft(signal_block, axis=1), axes=1)

            # 非相干积累: 对4096个通道的功率谱求和
            # Sum(|FFT|^2) across channels -> (64,)
            doppler_profile = np.sum(np.abs(fft_data) ** 2, axis=0)

            # 找峰值
            peak_doppler_idx = np.argmax(doppler_profile)

            # 换算速度
            # 频率轴
            freqs = scipy.fft.fftshift(scipy.fft.fftfreq(self.num_chirps, self.PRI))
            fd = freqs[peak_doppler_idx]

            # v = fd * lambda / 2
            v_est = fd * self.lambda_ / 2

            # 换算距离
            r_est = idx * self.c / (2 * self.Fs)

            results.append({
                'range_idx': idx,
                'range': r_est,
                'velocity': v_est,
                'doppler_profile': doppler_profile  # 用于画图
            })

        return results

    def visualize_rd_association(self, rd_map, precise_results):
        """
        绘制 RD 图并标注精确测量结果
        """
        # 坐标轴生成
        range_axis = np.arange(self.L) * self.c / (2 * self.Fs)
        vel_axis = scipy.fft.fftshift(scipy.fft.fftfreq(self.num_chirps, self.PRI)) * self.lambda_ / 2

        plt.figure(figsize=(12, 8))

        # 1. 绘制 RD Map (imshow)
        # 注意: extent 参数 [xmin, xmax, ymin, ymax]
        # X轴: 速度, Y轴: 距离 (通常雷达图习惯) 或反之
        # 这里我们设 X=距离, Y=速度
        plt.imshow(rd_map, aspect='auto', interpolation='nearest',
                   extent=[range_axis[0], range_axis[-1], vel_axis[0], vel_axis[-1]],
                   origin='lower', cmap='jet', vmin=-50, vmax=0)

        plt.colorbar(label='Normalized Power (dB)')

        # 2. 标注精确测量点
        print("\n=== 距离-速度 关联结果 ===")
        print(f"{'距离 (m)':<15} {'速度 (m/s)':<15} {'关联状态'}")
        print("-" * 45)

        for res in precise_results:
            r = res['range']
            v = res['velocity']
            print(f"{r:<15.2f} {v:<15.2f} Associated")

            # 在图上打点
            plt.scatter(r, v, color='white', s=100, edgecolors='black', marker='o', label='Detected Target')
            plt.text(r, v + 2, f"V={v:.1f}m/s", color='white', fontweight='bold', ha='center')

        # 设置显示范围
        plt.xlim(0, 1500)
        plt.ylim(-40, 40)  # 速度范围

        plt.xlabel('Range (m)')
        plt.ylabel('Velocity (m/s)')
        plt.title('Range-Doppler Map (Association Visualization)')

        # 添加理论真值线 (参考)
        truths = [(500, 10), (700, 30), (1000, 20)]
        for (tr, tv) in truths:
            plt.scatter(tr, tv, color='red', marker='x', s=100, label='Ground Truth')

        # 去重图例
        handles, labels = plt.gca().get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        plt.legend(by_label.values(), by_label.keys(), loc='upper right')

        plt.grid(True, alpha=0.3, color='white')
        plt.savefig('output/rd_map_association.png')
        print(f"\nRD图已保存至: output/rd_map_association.png")


if __name__ == "__main__":
    dp = DopplerProcessor()

    # 1. 生成可视化的 RD Map (基于单通道)
    rd_map_matrix = dp.generate_single_channel_rd_map()
    # 转置一下以适配 imshow (行是速度, 列是距离) -> (P, L)
    rd_map_viz = rd_map_matrix.T

    # 2. 计算精确速度 (基于全4096通道积累)
    measurements = dp.precise_velocity_estimation()

    # 3. 画图关联
    dp.visualize_rd_association(rd_map_viz, measurements)