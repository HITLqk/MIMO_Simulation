import numpy as np
import matplotlib.pyplot as plt
import os
import scipy.fft


class ZoomedDopplerVisualizer:
    def __init__(self):
        # 物理参数
        self.c = 3e8
        self.fc = 35e9
        self.lambda_ = self.c / self.fc
        self.Fs = 600e6
        self.PRI = 60e-6
        self.num_chirps = 64

        self.input_dir = 'output/pulse_compressed'
        self.output_dir = 'output/final_visualization'
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

        try:
            temp = np.load(os.path.join(self.input_dir, 'pulse_000.npy'))
            self.L = temp.shape[2]
        except FileNotFoundError:
            raise FileNotFoundError("错误：找不到脉冲压缩数据。")

    def generate_rd_map_data(self):
        """
        重新生成多通道积累的 RD 图数据 (无过滤的原始数据)
        """
        print("1. 正在生成原始 RD 图数据 (8x8通道积累)...")
        n_rx, n_tx = 8, 8
        rd_accum = np.zeros((self.L, self.num_chirps))
        window = np.hanning(self.num_chirps)
        data_subset = np.zeros((n_rx, n_tx, self.L, self.num_chirps), dtype=np.complex64)

        # 读取数据
        for p in range(self.num_chirps):
            file_path = os.path.join(self.input_dir, f'pulse_{p:03d}.npy')
            full_pulse = np.load(file_path)
            data_subset[:, :, :, p] = full_pulse[0:n_rx, 0:n_tx, :]
            if (p + 1) % 20 == 0: print(f"   读取进度: {p + 1}/{self.num_chirps}")

        # FFT 与 积累
        print("2. 执行 FFT 计算...")
        for i in range(n_rx):
            for j in range(n_tx):
                sig = data_subset[i, j, :, :]
                rd_complex = scipy.fft.fftshift(
                    scipy.fft.fft(sig * window[np.newaxis, :], axis=1),
                    axes=1
                )
                rd_accum += np.abs(rd_complex) ** 2

        # 转 dB 并归一化
        rd_map_db = 10 * np.log10(rd_accum + 1e-15)
        rd_map_db -= np.max(rd_map_db)
        return rd_map_db

    def visualize_zoomed_targets(self, rd_map):
        """
        生成三个目标的局部放大视图
        """
        print("3. 生成局部放大图像...")

        # 坐标轴定义
        range_axis = np.arange(self.L) * self.c / (2 * self.Fs)
        vel_axis = scipy.fft.fftshift(scipy.fft.fftfreq(self.num_chirps, self.PRI)) * self.lambda_ / 2

        # 目标中心点与真值
        targets = [
            {'r': 500, 'v': 10, 'label': 'Target 1 (500m, 10m/s)'},
            {'r': 700, 'v': 30, 'label': 'Target 2 (700m, 30m/s)'},
            {'r': 1000, 'v': 20, 'label': 'Target 3 (1000m, 20m/s)'}
        ]

        # 缩放窗口大小
        r_span = 60  # 显示中心前后 60m
        v_span = 15  # 显示中心前后 15m/s

        # 创建画布: 1行3列
        fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=False)

        # 统一色标范围，以便横向比较
        vmin, vmax = -40, 0

        for i, ax in enumerate(axes):
            tgt = targets[i]

            # 绘制完整的 RD 图 (使用原始数据，不进行人为抹黑，展示真实细节)
            im = ax.imshow(rd_map.T, aspect='auto', interpolation='nearest',
                           extent=[range_axis[0], range_axis[-1], vel_axis[0], vel_axis[-1]],
                           origin='lower', cmap='jet', vmin=vmin, vmax=vmax)

            # === 核心: 设置局部观察窗 ===
            ax.set_xlim(tgt['r'] - r_span, tgt['r'] + r_span)
            ax.set_ylim(tgt['v'] - v_span, tgt['v'] + v_span)

            # 标注真值位置
            ax.scatter(tgt['r'], tgt['v'], s=300, facecolors='none', edgecolors='white', linewidth=2, linestyle='--')

            # 标题与标签
            ax.set_title(tgt['label'], fontsize=11, fontweight='bold')
            ax.set_xlabel('Range (m)')
            if i == 0:
                ax.set_ylabel('Velocity (m/s)')

            # 网格
            ax.grid(True, alpha=0.4, color='white', linestyle=':')

        # 添加统一的色条
        fig.subplots_adjust(right=0.9)
        cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
        fig.colorbar(im, cax=cbar_ax, label='Normalized Power (dB)')

        # 保存与显示
        save_path = os.path.join(self.output_dir, 'rd_map_zoomed_details.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"完成！局部放大细节图已保存至: {save_path}")
        plt.show()


if __name__ == "__main__":
    try:
        viz = ZoomedDopplerVisualizer()
        # 1. 生成原始数据
        rd_data = viz.generate_rd_map_data()
        # 2. 生成局部放大图
        viz.visualize_zoomed_targets(rd_data)
    except Exception as e:
        print(f"运行出错: {e}")