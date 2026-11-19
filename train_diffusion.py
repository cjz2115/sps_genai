import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from app.diffusion import UNet, add_noise, T

device = "mps" if torch.backends.mps.is_available() else "cpu"
print("device:", device)

tf = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])
data = datasets.CIFAR10("data", train=True, download=True, transform=tf)
loader = DataLoader(data, batch_size=128, shuffle=True)

model = UNet().to(device)
opt = torch.optim.Adam(model.parameters(), lr=2e-4)

EPOCHS = 5
for epoch in range(EPOCHS):
    for x0, _ in __import__("tqdm").tqdm(loader):
        x0 = x0.to(device)
        t = torch.randint(0, T, (x0.shape[0],), device=device)
        noise = torch.randn_like(x0)
        xt = add_noise(x0, t, noise)
        loss = F.mse_loss(model(xt, t), noise)
        opt.zero_grad()
        loss.backward()
        opt.step()
    print("epoch", epoch, "loss", loss.item())

torch.save(model.cpu().state_dict(), "app/diffusion.pth")
