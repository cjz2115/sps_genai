import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from app.ebm import EnergyNet, sample_ebm

tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])
data = datasets.CIFAR10("data", train=True, download=True, transform=tf)
loader = DataLoader(data, batch_size=128, shuffle=True)

model = EnergyNet()
opt = torch.optim.Adam(model.parameters(), lr=1e-4)
buffer = torch.rand(8192, 3, 32, 32) * 2 - 1

EPOCHS = 2
for epoch in range(EPOCHS):
    for real, _ in __import__("tqdm").tqdm(loader):
        n = real.shape[0]
        idx = torch.randint(0, len(buffer), (n,))
        fake = sample_ebm(model, x=buffer[idx], steps=30)
        buffer[idx] = fake
        e_real = model(real)
        e_fake = model(fake)
        loss = e_real.mean() - e_fake.mean() + 0.1 * (e_real ** 2 + e_fake ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    print("epoch", epoch, "loss", loss.item())

torch.save(model.state_dict(), "app/ebm.pth")
