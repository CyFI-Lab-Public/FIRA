import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.models import mobilenet_v2
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import KFold


class Dataset(torch.utils.data.Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform

        self.images = []
        self.labels = []

        self.class_mapping = {
            'm60': 0,
            'rt_62a': 1
        }

        for class_name in self.class_mapping.keys():
            class_dir = os.path.join(data_dir, class_name)
            if not os.path.exists(class_dir):
                continue

            for image_file in os.listdir(class_dir):
                if image_file.endswith(('.png', '.jpg', '.jpeg')):
                    self.images.append(os.path.join(class_dir, image_file))
                    self.labels.append(self.class_mapping[class_name])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image_path = self.images[index]

        try:
            image = Image.open(image_path).convert('RGB')
        except Exception:
            image = Image.new('RGB', (224, 224), (0, 0, 0))

        label = self.labels[index]

        if self.transform:
            image = self.transform(image)

        return image, label


def evaluate(model, data_loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    accuracy = correct / total
    return accuracy


def train(model, train_loader, test_loader, device, num_epochs=10, threshold=0.95):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    best_accuracy = 0.0
    best_model_path = "best_model.pth"

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        total_batches = 0

        for i, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            total_batches += 1

        avg_loss = running_loss / total_batches
        scheduler.step()
        accuracy = evaluate(model, test_loader, device)

        print(f"epoch {epoch + 1}/{num_epochs}, loss: {avg_loss:.4f}, acc: {accuracy:.4f}")

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            torch.save(model.state_dict(), best_model_path)
            print(f"{accuracy:.4f}")

            if accuracy > threshold:
                break


def main():
    data_dir = "../data_collection"
    num_epochs = 20
    num_folds = 2

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    dataset = Dataset(data_dir, transform=transform)

    model = mobilenet_v2(pretrained=True)
    model.classifier[1] = nn.Linear(1280, 2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    kfold = KFold(n_splits=num_folds, shuffle=True, random_state=42)
    for fold, (train_idx, val_idx) in enumerate(kfold.split(dataset), 1):
        print(f"fold {fold}/{num_folds}")
        train_dataset = torch.utils.data.Subset(dataset, train_idx)
        val_dataset = torch.utils.data.Subset(dataset, val_idx)

        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)

        train(model, train_loader, val_loader, device, num_epochs)

    torch.save(model.state_dict(), "model.pth")


if __name__ == "__main__":
    main()