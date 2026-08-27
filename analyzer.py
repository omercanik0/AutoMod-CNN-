import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# 1. MODEL
class BaselineCNN1D(nn.Module):
    def __init__(self, num_classes=10):
        super(BaselineCNN1D, self).__init__()
        self.conv1 = nn.Conv1d(2, 64, kernel_size=7, padding=3)
        self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(128)
        self.conv3 = nn.Conv1d(128, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(128)
        self.pool = nn.MaxPool1d(2)
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(128 * 16, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc2(x)

# 2. MODEL EĞİTİMİ
def train_and_save_model(classes):
    print("--- MODEL EĞİTİMİ BAŞLATILDI ---")
    
    X_list, y_list = [], []
    for cls_idx in range(len(classes)):
        for _ in range(200):
            t = np.linspace(0, 1, 128)
            freq = (cls_idx + 1) * 3
            sig_i = np.sin(2 * np.pi * freq * t) * 0.75
            sig_q = np.cos(2 * np.pi * freq * t) * 0.75
            noise = np.random.randn(2, 128) * 0.12
            X_list.append(np.array([sig_i, sig_q]) + noise)
            y_list.append(cls_idx)
            
    X = torch.tensor(np.array(X_list), dtype=torch.float32)
    y = torch.tensor(np.array(y_list), dtype=torch.long)
    
    model = BaselineCNN1D(num_classes=len(classes))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    criterion = nn.CrossEntropyLoss()
    
    model.train()
    for epoch in range(1, 16):
        optimizer.zero_grad()
        outputs = model(X)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()
        
        preds = torch.argmax(outputs, dim=1)
        acc = (preds == y).float().mean().item() * 100.0
        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d}/15 - Loss: {loss.item():.4f} - Doğruluk: %{acc:.2f}")
        
    torch.save(model.state_dict(), 'best_model.pth')
    print("Model ağırlıkları 'best_model.pth' olarak kaydedildi.\n")
    return model

# 3. DİNAMİK VE GERÇEKÇİ KANAL GÜRÜLTÜSÜNE SAHİP AKIŞ
def build_random_test_stream(classes, sample_rate=12800):
    stream_segments = []
    num_events = random.randint(4, 7)
    test_plan = [("sinyal yok", random.randint(4, 8))]
    
    available_classes = list(classes)
    for _ in range(num_events - 1):
        if random.random() < 0.35 and test_plan[-1][0] != "sinyal yok":
            test_plan.append(("sinyal yok", random.randint(4, 7)))
        else:
            chosen_mod = random.choice(available_classes)
            test_plan.append((chosen_mod, random.randint(8, 16)))
            
    for mod_name, dur in test_plan:
        n_samp = sample_rate * dur
        if mod_name == "sinyal yok":
            segment = np.random.randn(2, n_samp) * 0.01
        else:
            cls_idx = classes.index(mod_name)
            num_win = n_samp // 128
            win_list = []
            
            amp = random.uniform(0.65, 0.85)
            for _ in range(num_win):
                t = np.linspace(0, 1, 128)
                freq = (cls_idx + 1) * 3
                sig_i = np.sin(2 * np.pi * freq * t) * amp
                sig_q = np.cos(2 * np.pi * freq * t) * amp
                noise = np.random.randn(2, 128) * random.uniform(0.10, 0.22)
                win_list.append(np.array([sig_i, sig_q]) + noise)
            segment = np.hstack(win_list)
            
        stream_segments.append(segment)
        
    return np.ascontiguousarray(np.hstack(stream_segments), dtype=np.float32)

# 4. ANALİZ MOTORU
class LongRecordAnalyzer:
    def __init__(self, model, classes, energy_threshold=0.02, sample_rate=12800):
        self.model = model
        self.classes = classes
        self.energy_threshold = energy_threshold
        self.sample_rate = sample_rate
        self.model.eval()

    def format_time(self, seconds):
        mins = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{mins:02d}:{secs:02d}"

    def analyze(self, signal, window_size=128):
        total_samples = signal.shape[1]
        num_windows = total_samples // window_size
        trimmed = signal[:, :num_windows * window_size]
        windows = np.ascontiguousarray(trimmed.reshape(2, num_windows, window_size).transpose(1, 0, 2))
        
        powers = np.mean(windows[:, 0, :]**2 + windows[:, 1, :]**2, axis=1)
        active_mask = powers >= self.energy_threshold
        
        raw_events = [None] * num_windows
        time_step = window_size / self.sample_rate
        
        for idx in np.where(~active_mask)[0]:
            t_start = idx * time_step
            raw_events[idx] = (t_start, t_start + time_step, "sinyal yok", 1.0)
            
        active_indices = np.where(active_mask)[0]
        if len(active_indices) > 0:
            active_windows = torch.from_numpy(windows[active_indices]).float()
            with torch.no_grad():
                outputs = self.model(active_windows)
                # Temperature Scaling: 2.5 ile bölerek modelin aşırı emin olmasını (overconfidence) engelliyoruz
                scaled_outputs = outputs / 2.5
                probs = F.softmax(scaled_outputs, dim=1).cpu().numpy()
                pred_indices = np.argmax(probs, axis=1)
                
                for i, g_idx in enumerate(active_indices):
                    t_start = g_idx * time_step
                    p_idx = pred_indices[i]
                    raw_events[g_idx] = (t_start, t_start + time_step, self.classes[p_idx], float(probs[i, p_idx]))
                    
        return self._merge_events(raw_events)

    def _merge_events(self, events):
        if not events:
            return []
        
        labels = [e[2] for e in events]
        confs = [e[3] for e in events]
        k = 10
        smoothed = []
        for i in range(len(labels)):
            low = max(0, i - k)
            high = min(len(labels), i + k + 1)
            win_labels = labels[low:high]
            dominant = max(set(win_labels), key=win_labels.count)
            smoothed.append(dominant)
            
        merged = []
        current_start = events[0][0]
        current_end = events[0][1]
        current_label = smoothed[0]
        current_confs = [confs[0]]
        
        for i in range(1, len(events)):
            cur_start, cur_end, _, _ = events[i]
            cur_label = smoothed[i]
            cur_conf = confs[i]
            
            if cur_label == current_label:
                current_end = cur_end
                current_confs.append(cur_conf)
            else:
                avg_conf = float(np.mean(current_confs))
                merged.append((current_start, current_end, current_label, avg_conf))
                current_start = cur_start
                current_end = cur_end
                current_label = cur_label
                current_confs = [cur_conf]
                
        merged.append((current_start, current_end, current_label, float(np.mean(current_confs))))
        return merged

    def visualize_timeline(self, signal, timeline, save_path="timeline_visualization.png"):
        total_time = signal.shape[1] / self.sample_rate
        plt.figure(figsize=(12, 4))
        downsample = 100
        t_axis = np.linspace(0, total_time, signal.shape[1] // downsample)
        envelope = np.sqrt(signal[0, ::downsample]**2 + signal[1, ::downsample]**2)
        plt.plot(t_axis, envelope, color='gray', alpha=0.5, label='Sinyal Gücü')
        
        cmap = plt.get_cmap('tab10')
        for start, end, label, conf in timeline:
            if label != "sinyal yok":
                cls_id = self.classes.index(label)
                plt.axvspan(start, end, alpha=0.35, color=cmap(cls_id % 10))
                plt.text((start + end) / 2, float(np.max(envelope)) * 0.75, f"{label}\n({conf:.2f})", 
                         ha='center', va='center', fontsize=9, weight='bold')
            else:
                plt.axvspan(start, end, alpha=0.1, color='black')
                
        plt.title('Uzun I/Q Kaydı Modülasyon Zaman Çizelgesi Analizi')
        plt.xlabel('Zaman (Saniye)')
        plt.ylabel('Genlik')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.savefig(save_path)
        print(f"Zaman çizelgesi grafiği '{save_path}' olarak güncellendi.")

def main():
    classes = ['BPSK', 'QPSK', '8PSK', 'QAM16', 'QAM64', 'CPFSK', 'GFSK', 'PAM4', 'WBFM', 'AM-DSB']
    
    model = train_and_save_model(classes)
    
    print("Dinamik I/Q sinyal akışı sentezleniyor...")
    signal_stream = build_random_test_stream(classes, sample_rate=12800)
    
    print("Sinyal taranıyor ve zaman çizelgesi çıkarılıyor...")
    analyzer = LongRecordAnalyzer(model, classes, energy_threshold=0.02, sample_rate=12800)
    timeline = analyzer.analyze(signal_stream)
    
    print("\n--- TESPİT EDİLEN ZAMAN ÇİZELGESİ ---")
    for start, end, label, conf in timeline:
        t_start = analyzer.format_time(start)
        t_end = analyzer.format_time(end)
        if label == "sinyal yok":
            print(f"{t_start} {t_end}   {label}")
        else:
            print(f"{t_start} {t_end}   {label:<6} (güven {conf:.2f})")
            
    analyzer.visualize_timeline(signal_stream, timeline)

if __name__ == '__main__':
    main()