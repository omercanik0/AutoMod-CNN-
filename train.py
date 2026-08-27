import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from models import BaselineCNN1D

def generate_mock_data(num_samples_per_snr=80):
    classes = ['BPSK', 'QPSK', '8PSK', 'QAM16', 'QAM64', 'CPFSK', 'GFSK', 'PAM4', 'WBFM', 'AM-DSB']
    snrs = list(range(-20, 20, 2))
    
    data_list, label_list, snr_list = [], [], []
    for snr in snrs:
        snr_linear = 10 ** (snr / 10.0)
        for class_idx, _ in enumerate(classes):
            for _ in range(num_samples_per_snr):
                t = np.linspace(0, 1, 128)
                sig_i = np.sin(2 * np.pi * (class_idx + 2) * t)
                sig_q = np.cos(2 * np.pi * (class_idx + 2) * t)
                signal_2d = np.array([sig_i, sig_q])
                
                noise = np.random.randn(2, 128) / np.sqrt(snr_linear + 1e-6)
                noisy_signal = signal_2d + noise
                
                data_list.append(noisy_signal)
                label_list.append(class_idx)
                snr_list.append(snr)
                
    return (
        torch.tensor(np.array(data_list), dtype=torch.float32),
        torch.tensor(np.array(label_list), dtype=torch.long),
        classes
    )

def main():
    print("Sentetik veri seti uretiliyor...")
    X, y, classes = generate_mock_data(num_samples_per_snr=80)
    
    train_loader = DataLoader(TensorDataset(X, y), batch_size=64, shuffle=True)
    
    # Hizli baslatma icin dogrudan CPU kullan
    device = torch.device('cpu')
    model = BaselineCNN1D(num_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    print("Egitim basladi...")
    for epoch in range(5):
        model.train()
        total_loss = 0
        for data, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(data)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/5 - Loss: {total_loss/len(train_loader):.4f}")
        
    torch.save(model.state_dict(), 'best_model.pth')
    print("Model 'best_model.pth' olarak basariyla kaydedildi.")

if __name__ == '__main__':
    main()