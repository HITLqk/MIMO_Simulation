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
        self.output_dir = 'output/velocity_processing'

        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

        # 自动获取快时间长度 L
        try:
            temp = np.load(os.path.join(self.input_dir, 'pulse_000.npy'))
            self.L = temp.shape[2]
            self.M_total = temp.shape[0] * temp.shape[1]  # 4096
        except FileNotFoundError:
            raise FileNotFoundError("未找到脉冲压缩数据，请先运行上一频段的代码。")

        # 预设的检测距离索引 (通常来自CFAR检测结果)
        # 500m -> idx 2000, 700m -> idx 2800, 1000m -> idx 4000
        self.target_indices = [2000, 2800, 4000]

    def generate_integrated_rd_map(self):
        """
        生成全通道积累 RD 图 (解决亮线问题)
        策略: 选取 8x8=64 个通道进行非相干积累
        """
        print("正在生成多通道积累 RD 图 (抑制互相关噪声)...")

        # 选取前 8 个接收阵元 和 前 8 个虚拟发射通道
        n_rx_select = 8
        n_tx_select = 8

        # 容器: [Rx, Tx, L, P]
        # 内存占用估算: 8*8*24000*64 * 8bytes ≈ 750MB (安全)
        data_subset = np.zeros((n_rx_select, n_tx_select, self.L, self.num_chirps), dtype=np.complex64)

        print("  1. 加载并抽取数据...")
        for p in range(self.num_chirps):
            file_path = os.path.join(self.input_dir, f'pulse_{p:03d}.npy')
            # 加载整个脉冲数据: (Nr=64, M=64, L)
            # 注意: 这一步会有短暂的大内存开销，读取后只保留切片
            full_pulse = np.load(file_path)

            # 切片: 只取前8x8个通道
            data_subset[:, :, :, p] = full_pulse[0:n_rx_select, 0:n_tx_select, :]

            if (p + 1) % 10 == 0:
                print(f"     已加载脉冲: {p + 1}/{self.num_chirps}")

        print("  2. 执行 FFT 与非相干积累...")
        # 容器: 累加后的 RD 图 (功率)
        rd_accum = np.zeros((self.L, self.num_chirps))
        window = np.hanning(self.num_chirps)

        # 遍历选中的 64 个通道
        for i in range(n_rx_select):
            for j in range(n_tx_select):
                # 提取慢时间信号: (L, P)
                sig = data_subset[i, j, :, :]

                # 加窗并 FFT (axis=1 是慢时间维)
                # fftshift 将 0Hz 移到中心
                rd_complex = scipy.fft.fftshift(
                    scipy.fft.fft(sig * window[np.newaxis, :], axis=1),
                    axes=1
                )

                # 计算功率并累加: Sum(|RD|^2)
                rd_accum += np.abs(rd_complex) ** 2

        # 3. 转对数刻度 (dB)
        print("  3. 归一化与制图...")
        rd_map_db = 10 * np.log10(rd_accum + 1e-15)
        rd_map_db -= np.max(rd_map_db)  # 归一化到 0dB

        return rd_map_db

    def precise_velocity_estimation(self):
        """
        目标点精确测速
        策略: 针对检测到的距离门，提取所有 4096 个通道的数据进行 FFT
        """
        print("\n正在对目标距离点进行全通道 (4096通道) 精确测速...")

        results = []

        # 容器: [目标数, 4096通道, 64脉冲]
        targets_slow_time = np.zeros((len(self.target_indices), self.M_total, self.num_chirps), dtype=np.complex64)

        # 1. 遍历文件提取特定距离点的数据
        for p in range(self.num_chirps):
            file_path = os.path.join(self.input_dir, f'pulse_{p:03d}.npy')
            data = np.load(file_path)  # (64, 64, L)
            data_flat = data.reshape(self.M_total, self.L)

            for i, idx in enumerate(self.target_indices):
                targets_slow_time[i, :, p] = data_flat[:, idx]

            if (p + 1) % 20 == 0: print(f"  精确测速数据读取: {p + 1}/{self.num_chirps}")

        # 2. 对每个目标做全通道处理
        freqs = scipy.fft.fftshift(scipy.fft.fftfreq(self.num_chirps, self.PRI))

        for i, idx in enumerate(self.target_indices):
            # 获取数据: (4096, 64)
            sig_block = targets_slow_time[i]

            # FFT
            fft_data = scipy.fft.fftshift(scipy.fft.fft(sig_block, axis=1), axes=1)

            # 4096通道非相干积累
            doppler_profile = np.sum(np.abs(fft_data) ** 2, axis=0)

            # 找峰值
            peak_idx = np.argmax(doppler_profile)
            fd = freqs[peak_idx]
            v_est = fd * self.lambda_ / 2

            # 换算距离
            r_est = idx * self.c / (2 * self.Fs)

            results.append({
                'range': r_est,
                'velocity': v_est
            })
            print(f"  目标 @ {r_est:.1f}m -> 估计速度: {v_est:.2f} m/s")

        return results

    def visualize(self, rd_map, precise_results):
        """
        绘制最终结果
        """
        # 坐标轴
        range_axis = np.arange(self.L) * self.c / (2 * self.Fs)
        vel_axis = scipy.fft.fftshift(scipy.fft.fftfreq(self.num_chirps, self.PRI)) * self.lambda_ / 2

        plt.figure(figsize=(12, 8))

        # 绘制 RD 图 (使用 extent 设定物理坐标)
        # 注意: imshow 的原点默认在左上，我们需要 origin='lower'
        # aspect='auto' 自动调整长宽比
        plt.imshow(rd_map.T, aspect='auto', interpolation='nearest',
                   extent=[range_axis[0], range_axis[-1], vel_axis[0], vel_axis[-1]],
                   origin='lower', cmap='jet', vmin=-35, vmax=0)

        cbar = plt.colorbar()
        cbar.set_label('Normalized Power (dB)')

        # 标注精确测量点
        for res in precise_results:
            r = res['range']
            v = res['velocity']
            plt.scatter(r, v, s=80, facecolors='none', edgecolors='white', linewidth=2, label='Estimated')
            plt.text(r, v + 2, f"{v:.1f}m/s", color='white', fontweight='bold', ha='center')

        # 标注真值 (Ground Truth)
        truths = [(500, 10), (700, 30), (1000, 20)]
        for (tr, tv) in truths:
            plt.scatter(tr, tv, color='red', marker='x', s=100, label='Ground Truth')

        plt.xlabel('Range (m)')
        plt.ylabel('Velocity (m/s)')
        plt.title('Integrated Range-Doppler Map (64-Channel Accumulation)')
        plt.xlim(0, 1500)
        plt.ylim(-40, 40)

        # 去重图例
        handles, labels = plt.gca().get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        plt.legend(by_label.values(), by_label.keys(), loc='upper right')

        plt.grid(True, alpha=0.3, color='white', linestyle='--')

        save_path = os.path.join(self.output_dir, 'rd_map_final.png')
        plt.savefig(save_path)
        print(f"\n图表已保存至: {save_path}")


if __name__ == "__main__":
    try:
        processor = DopplerProcessor()

        # 1. 生成高质量 RD 图
        rd_map = processor.generate_integrated_rd_map()

        # 2. 计算精确速度
        measurements = processor.precise_velocity_estimation()

        # 3. 可视化
        processor.visualize(rd_map, measurements)

    except Exception as e:
        print(f"发生错误: {e}")