import numpy as np
import matplotlib.pyplot as plt
import os
import scipy.signal as signal


class RangeDetector:
    def __init__(self):
        # 物理参数
        self.c = 3e8
        self.Fs = 600e6

        # 路径配置
        self.input_dir = 'output/pulse_compressed'
        self.output_dir = 'output/range_detection'
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

        # 真实目标信息 (用于误差评估)
        self.ground_truth = {
            'Target 1': 500.0,
            'Target 2': 1000.0,
            'Target 3': 700.0
        }

    def load_and_integrate(self):
        """
        加载所有脉冲数据并进行非相干积累
        """
        print("开始加载脉冲数据并进行全通道非相干积累...")

        # 自动探测快时间点数 L
        first_pulse = np.load(os.path.join(self.input_dir, 'pulse_000.npy'))
        self.L = first_pulse.shape[2]
        self.total_power = np.zeros(self.L)

        # 遍历所有脉冲文件
        pulse_count = 0
        while True:
            file_path = os.path.join(self.input_dir, f'pulse_{pulse_count:03d}.npy')
            if not os.path.exists(file_path):
                break

            # 加载数据 (Nr, M, L)
            data = np.load(file_path)

            # 步骤 1: 当前脉冲内的通道积累
            # Sum over Nr and M dimensions -> (L,)
            pulse_power = np.sum(np.abs(data) ** 2, axis=(0, 1))

            # 步骤 2: 跨脉冲积累
            self.total_power += pulse_power

            pulse_count += 1
            if pulse_count % 10 == 0:
                print(f"  已处理脉冲: {pulse_count}")

        print(f"共处理 {pulse_count} 个脉冲。积累完成。")

        # 归一化 (方便显示和处理)
        # 转换为 dB 刻度前先加一个小值防止 log(0)
        self.total_power_db = 10 * np.log10(self.total_power + 1e-15)
        # 归一化到 0 dB
        self.max_power = np.max(self.total_power_db)
        self.total_power_db -= self.max_power

    def detect_peaks(self, threshold_db=-20, min_dist=50):
        """
        基于门限的峰值检测与高精度插值
        """
        print(f"开始峰值检测 (门限: {threshold_db} dB)...")

        # 1. 粗略峰值搜索 (基于 signal.find_peaks)
        # height: 门限
        # distance: 最小峰间距 (采样点数)，避免旁瓣被误检
        # 这里 min_dist 设为 50 点 (约 12.5米)，防止同一目标的旁瓣分裂
        peaks, properties = signal.find_peaks(
            self.total_power_db,
            height=threshold_db,
            distance=min_dist
        )

        results = []
        for peak_idx in peaks:
            # 2. 高精度插值 (Parabolic Interpolation)
            # 引用文档公式
            y0 = self.total_power[peak_idx]
            y_minus = self.total_power[peak_idx - 1]
            y_plus = self.total_power[peak_idx + 1]

            # delta = (y_-1 - y_+1) / (2 * (y_-1 - 2y_0 + y_+1)) ?
            # 注意: 通常公式是 peak shift based on log magnitude or magnitude fitting.
            # 文档公式 : delta = (y_-1 - y_+1) / (2 * (y_-1 - 2y_0 + y_+1))
            # 这里的 y 应该是线性功率值还是 dB 值?
            # 通常抛物线拟合适用于 log 域 (dB) 比较接近抛物线，或者线性域的高斯峰顶。
            # 我们使用 dB 值进行拟合，通常更稳健。

            y0_db = self.total_power_db[peak_idx]
            ym_db = self.total_power_db[peak_idx - 1]
            yp_db = self.total_power_db[peak_idx + 1]

            denom = 2 * (ym_db - 2 * y0_db + yp_db)
            if abs(denom) < 1e-6:
                delta = 0
            else:
                delta = (ym_db - yp_db) / denom
                # 修正符号: 文档公式的分母通常是负数 (因为 y0 是峰值)，分子根据斜率决定
                # 标准公式: delta = 0.5 * (y-1 - y+1) / (y-1 - 2y0 + y+1)
                # 让我们用标准的三点插值公式
                delta = 0.5 * (ym_db - yp_db) / (ym_db - 2 * y0_db + yp_db)

            # 修正后的精细索引
            fine_idx = peak_idx + delta

            # 3. 转换为物理距离
            # R = time * c / 2 = (idx / Fs) * c / 2
            range_val = fine_idx * self.c / (2 * self.Fs)
            power_val = self.total_power_db[peak_idx]

            results.append({
                'index': peak_idx,
                'range': range_val,
                'power': power_val
            })

        return results

    def visualize(self, detections):
        """
        绘制距离谱和检测结果
        """
        range_axis = np.arange(self.L) * self.c / (2 * self.Fs)

        plt.figure(figsize=(12, 6))
        plt.plot(range_axis, self.total_power_db, label='Integrated Range Profile')

        # 标记检测到的目标
        print("\n--- 检测结果报告 ---")
        print(f"{'目标索引':<10} {'检测距离 (m)':<15} {'幅度 (dB)':<10} {'最近真值 (m)':<15} {'误差 (m)':<10}")
        print("-" * 65)

        for det in detections:
            r = det['range']
            p = det['power']

            # 寻找匹配的真值计算误差
            min_err = float('inf')
            matched_name = "Unknown"
            for name, truth in self.ground_truth.items():
                err = abs(r - truth)
                if err < min_err:
                    min_err = err
                    matched_name = name

            print(
                f"{det['index']:<10} {r:<15.4f} {p:<10.2f} {self.ground_truth.get(matched_name, '-'):<15} {min_err:<10.4f}")

            plt.plot(r, p, 'ro')
            plt.text(r, p + 2, f"{r:.1f}m", ha='center', color='red', fontsize=9)

        # 标记真值线
        for name, r in self.ground_truth.items():
            plt.axvline(x=r, color='g', linestyle='--', alpha=0.5, label=f'True {name}')

        plt.title('Fast-time Range Measurement (Non-coherent Integration)')
        plt.xlabel('Range (m)')
        plt.ylabel('Normalized Power (dB)')
        plt.legend()
        plt.grid(True)
        plt.xlim(0, 1500)  # 聚焦感兴趣区域
        plt.ylim(-60, 5)

        save_path = os.path.join(self.output_dir, 'range_profile.png')
        plt.savefig(save_path)
        print(f"\n图表已保存至: {save_path}")


if __name__ == "__main__":
    detector = RangeDetector()
    try:
        detector.load_and_integrate()
        detections = detector.detect_peaks()
        detector.visualize(detections)
    except Exception as e:
        print(f"发生错误: {e}")