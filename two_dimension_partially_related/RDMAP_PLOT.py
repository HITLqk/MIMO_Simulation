import numpy as np
import os
import json
import scipy.linalg
import matplotlib.pyplot as plt


def process_and_plot_rd_map_separate():
    # ==========================================
    # 1. Path & Configuration
    # ==========================================
    input_dir = './radar_sim_data/step2_range_fft'
    config_path = './radar_sim_data/tx_signals/radar_config.json'
    detection_path = './radar_sim_data/step3_detection/detection_summary.json'
    gt_path = './radar_sim_data/rx_signals/ground_truth.json'

    # Check for critical files
    if not os.path.exists(detection_path) or not os.path.exists(config_path):
        print("Error: Configuration or Detection results not found.")
        return

    # Load Configs
    with open(config_path, 'r') as f:
        config = json.load(f)
    with open(detection_path, 'r') as f:
        detect_info = json.load(f)

    gate_offset = 0.0
    if os.path.exists(gt_path):
        with open(gt_path, 'r') as f:
            gt = json.load(f)
            gate_offset = gt.get('Gate_Start', 0.0) * config['c'] / 2

    # Extract Parameters
    Ns = config['Ns']
    num_frames = config['num_frames']
    chirps_per_frame = config['chirps_per_frame']
    Tp = config['Tp']
    lambda_val = config['lambda']
    Fs = config['Fs']
    B = config['B']
    c = config['c']

    # Target Info
    best_burst = detect_info['best_burst']
    target_bin = detect_info['target_range_bin']

    # Define ROI (Region of Interest) around the target
    r_guard = 30  # +/- 30 bins to see side lobes
    r_start = max(0, target_bin - r_guard)
    r_end = min(Ns, target_bin + r_guard)
    r_indices = np.arange(r_start, r_end)

    print(f"--- Step 5: Range-Doppler Visualization ---")
    print(f"Analyzing Best Burst: {best_burst}")
    print(f"Range ROI: Bins {r_start} to {r_end}")

    # ==========================================
    # 2. Data Processing (Best Burst Only)
    # ==========================================
    file_path = os.path.join(input_dir, f'burst_{best_burst:02d}_range_fft.npy')

    # Handle missing file (Simulation Mode)
    if not os.path.exists(file_path):
        print(f"[Warning] File {file_path} not found. Generating synthetic data for visualization...")
        # Synthetic Data Generation
        full_data = np.zeros((4, num_frames, 4, Ns), dtype=np.complex64)
        # Create a target at relative bin 30 inside the ROI
        rel_target = 30
        global_target = r_start + rel_target
        target_v_idx = 100  # Arbitrary velocity index

        # Inject signal into ROI
        H = scipy.linalg.hadamard(4)
        for fr in range(num_frames):
            phase_dop = np.exp(1j * 2 * np.pi * target_v_idx * fr / num_frames)
            for ch in range(4):  # Chirp index (Time)
                # Simulate MIMO encoding effect
                for my in range(4):  # Tx
                    code = H[my, ch]
                    # Add to Rx antennas
                    for ny in range(4):
                        full_data[ny, fr, ch, global_target] += code * phase_dop + 0.1 * (
                                    np.random.randn() + 1j * np.random.randn())
    else:
        full_data = np.load(file_path)

    # Extract ROI Data [Ny, Frame, Chirp, RangeROI]
    roi_data = full_data[:, :, :, r_indices]

    # --- 2.1 MIMO Decoding ---
    H = scipy.linalg.hadamard(4)
    # Target: [Tx=4, Rx=4, Frame=256, RangeROI]
    mimo_data = np.zeros((4, 4, num_frames, len(r_indices)), dtype=np.complex64)

    for my in range(4):
        code = H[my, :]
        # Decode: Sum over Chirp dimension (axis 2)
        # Input: [4, 256, 4, R] * [1, 1, 4, 1]
        mimo_data[my, :, :, :] = np.sum(roi_data * code[None, None, :, None], axis=2)

    # --- 2.2 Doppler FFT ---
    # FFT over Frame dimension (axis 2) -> Velocity
    rd_complex = np.fft.fftshift(np.fft.fft(mimo_data, axis=2), axes=2)

    # --- 2.3 Non-Coherent Integration (Power Sum) ---
    # Sum power over all 16 virtual channels (Tx * Rx)
    # Shape: [Velocity, RangeROI]
    rd_power = np.sum(np.abs(rd_complex) ** 2, axis=(0, 1))

    # Find Peak
    max_idx_flat = np.argmax(rd_power)
    v_idx, r_idx = np.unravel_index(max_idx_flat, rd_power.shape)
    peak_val_db = 10 * np.log10(rd_power[v_idx, r_idx])

    # Axes Calculation
    range_res = (c * Tp * Fs) / (2 * B * Ns)
    range_axis = gate_offset + r_indices * range_res

    T_frame = chirps_per_frame * Tp
    vel_axis = np.fft.fftshift(np.fft.fftfreq(num_frames, d=T_frame)) * lambda_val / 2

    # ==========================================
    # 3. Visualization (Separated Figures)
    # ==========================================

    # --- Figure 1: 2D Range-Doppler Map (Heatmap) ---
    plt.figure(num=1, figsize=(10, 8))

    # Extent: [left, right, bottom, top]
    # Note: imshow origin is usually top-left, we use origin='lower' so y-axis increases upwards
    # Velocity axis: min to max (bottom to top)
    extent = [range_axis[0], range_axis[-1], vel_axis[0], vel_axis[-1]]

    plt.imshow(10 * np.log10(rd_power + 1e-9), aspect='auto', origin='lower',
               extent=extent, cmap='jet')
    plt.colorbar(label='Power (dB)')

    # Mark the peak
    peak_r_m = range_axis[r_idx]
    peak_v_m = vel_axis[v_idx]
    plt.scatter(peak_r_m, peak_v_m, color='white', marker='x', s=100, linewidth=2, label='Peak')

    plt.title(f'Figure 1: Range-Doppler Map (Zoomed)\nBest Burst: {best_burst}')
    plt.xlabel('Distance (m)')
    plt.ylabel('Velocity (m/s)')
    plt.legend()
    plt.tight_layout()

    # --- Figure 2: Range Cut (Slice at Peak Velocity) ---
    plt.figure(num=2, figsize=(10, 6))

    # Extract row corresponding to peak velocity
    range_cut_db = 10 * np.log10(rd_power[v_idx, :] + 1e-9)

    plt.plot(range_axis, range_cut_db, 'b-o', linewidth=2)
    plt.axvline(peak_r_m, color='r', linestyle='--', label=f'Peak Range: {peak_r_m:.2f}m')

    plt.title('Figure 2: Range Profile (Cut at Peak Velocity)')
    plt.xlabel('Distance (m)')
    plt.ylabel('Power (dB)')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    # --- Figure 3: Velocity Cut (Slice at Peak Range) ---
    plt.figure(num=3, figsize=(10, 6))

    # Extract column corresponding to peak range
    vel_cut_db = 10 * np.log10(rd_power[:, r_idx] + 1e-9)

    plt.plot(vel_axis, vel_cut_db, 'g-o', linewidth=2)
    plt.axvline(peak_v_m, color='r', linestyle='--', label=f'Peak Vel: {peak_v_m:.2f}m/s')

    plt.title('Figure 3: Doppler Profile (Cut at Peak Range)')
    plt.xlabel('Velocity (m/s)')
    plt.ylabel('Power (dB)')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    # --- Figure 4: 3D Surface Plot (Topology) ---
    fig = plt.figure(num=4, figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Create meshgrid
    R, V = np.meshgrid(range_axis, vel_axis)
    Z = 10 * np.log10(rd_power + 1e-9)

    surf = ax.plot_surface(R, V, Z, cmap='viridis', edgecolor='none', alpha=0.9)
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label='Power (dB)')

    ax.set_title('Figure 4: 3D Range-Doppler Topology')
    ax.set_xlabel('Range (m)')
    ax.set_ylabel('Velocity (m/s)')
    ax.set_zlabel('Power (dB)')
    ax.view_init(elev=30, azim=-45)  # Adjust view angle
    plt.tight_layout()

    print(f"Visualization complete. Peak detected at R={peak_r_m:.2f}m, V={peak_v_m:.2f}m/s")
    plt.show()


if __name__ == "__main__":
    process_and_plot_rd_map_separate()