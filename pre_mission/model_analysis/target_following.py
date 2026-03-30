import json
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import torchvision.transforms as transforms
from torchvision.models import mobilenet_v2
from PIL import Image
from captum.attr import LayerConductance
from tqdm import tqdm
import time
from collections import defaultdict

print(os.getcwd())


class Dataset(torch.utils.data.Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform

        self.images = []
        self.labels = []

        m60_dir = os.path.join(data_dir, 'm60')
        if os.path.exists(m60_dir):
            for image_file in os.listdir(m60_dir):
                if image_file.endswith(('.png', '.jpg', '.jpeg')):
                    self.images.append(os.path.join(m60_dir, image_file))
                    self.labels.append(0)

        rt62a_dir = os.path.join(data_dir, 'rt_62a')
        if os.path.exists(rt62a_dir):
            for image_file in os.listdir(rt62a_dir):
                if image_file.endswith(('.png', '.jpg', '.jpeg')):
                    self.images.append(os.path.join(rt62a_dir, image_file))
                    self.labels.append(1)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image_path = self.images[index]
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"Error loading {image_path}: {e}")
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


def predict(image_path, model, device):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # Normalize RGB images
    ])

    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        model.eval()
        output = model(image_tensor)
        print(output.data)
        _, predicted_label = torch.max(output.data, 1)
        predicted_label = predicted_label.item()

    return predicted_label


def find_top_neurons(image_dir, train_dataset, test_dataset, model, device, layers, layer_names, top_n=50,
                     threshold=0.8, num_unique=10, num_shared=40):
    start_time = time.time()

    all_neuron_scores = {layer: {} for layer in layers}
    category_image_counts = defaultdict(int)

    for i in tqdm(range(len(train_dataset)), desc="train images", unit="image"):
        image, correct_label = train_dataset[i]
        image = image.to(device)
        category_image_counts[correct_label] += 1

        for layer in layers:
            layer_cond = LayerConductance(model, layer)
            attributions = layer_cond.attribute(image.unsqueeze(0), target=correct_label)

            if attributions.dim() == 4:
                channel_conductances = attributions.sum(dim=(2, 3))
            elif attributions.dim() == 2:
                channel_conductances = attributions
            else:
                raise ValueError(f"unexpected attribution dimension: {attributions.dim()}")

            avg_channel_conductances = channel_conductances.mean(dim=0).cpu().detach().numpy()

            for neuron_idx, score in enumerate(avg_channel_conductances):
                if (correct_label, neuron_idx) not in all_neuron_scores[layer]:
                    all_neuron_scores[layer][(correct_label, neuron_idx)] = 0
                all_neuron_scores[layer][(correct_label, neuron_idx)] += score

    for layer in layers:
        for (category, neuron_idx), total_score in all_neuron_scores[layer].items():
            all_neuron_scores[layer][(category, neuron_idx)] = total_score / category_image_counts[category]

    all_categories = list(category_image_counts.keys())
    num_categories = len(all_categories)

    output = {
        "target_layers": layer_names,
        "important_neurons_list": {}
    }

    for category in all_categories:
        output["important_neurons_list"][f"cate{category}"] = [[] for _ in range(len(layers))]

    for layer_idx, layer in enumerate(layers):
        print(f"layer: {layer_names[layer_idx]}")

        neuron_appearance = defaultdict(int)
        neuron_importance = defaultdict(lambda: defaultdict(float))

        category_top_neurons = {}

        for category in all_categories:
            category_neurons = [(neuron_idx, score) for (cat, neuron_idx), score in all_neuron_scores[layer].items()
                                if cat == category]

            category_neurons.sort(key=lambda x: x[1], reverse=True)

            category_top_neurons[category] = category_neurons

            for neuron_idx, score in category_neurons:
                if score > 0:
                    neuron_appearance[neuron_idx] += 1
                    neuron_importance[neuron_idx][category] = score

        neurons_by_appearance = [(neuron_idx, count) for neuron_idx, count in neuron_appearance.items()]
        neurons_by_appearance.sort(key=lambda x: x[1], reverse=True)  # Sort by appearance count (highest first)

        shared_neurons = [neuron_idx for neuron_idx, _ in neurons_by_appearance[:num_shared]]

        appearance_stats = {}
        for neuron_idx in shared_neurons:
            count = neuron_appearance[neuron_idx]
            if count not in appearance_stats:
                appearance_stats[count] = 0
            appearance_stats[count] += 1

        used_unique_neurons = set()

        for category in all_categories:
            category_neurons = category_top_neurons[category]

            unique_candidates = [(n, s) for n, s in category_neurons if n not in shared_neurons]

            unique_neurons = []
            for neuron_idx, score in unique_candidates:
                if neuron_idx not in used_unique_neurons:
                    unique_neurons.append(neuron_idx)
                    used_unique_neurons.add(neuron_idx)
                    if len(unique_neurons) >= num_unique:
                        break

            if len(unique_neurons) < num_unique:
                remaining_needed = num_unique - len(unique_neurons)
                remaining_candidates = [(n, s) for n, s in unique_candidates
                                        if n not in unique_neurons and n not in used_unique_neurons]

                for neuron_idx, _ in remaining_candidates[:remaining_needed]:
                    unique_neurons.append(neuron_idx)
                    used_unique_neurons.add(neuron_idx)

            shared_for_category = [(n, neuron_importance[n][category]) for n in shared_neurons]
            shared_for_category.sort(key=lambda x: x[1], reverse=True)

            category_final_neurons = unique_neurons + [n for n, _ in shared_for_category]

            category_final_neurons = category_final_neurons[:top_n]

            output["important_neurons_list"][f"cate{category}"][layer_idx] = [int(n) for n in category_final_neurons]

    with open(f"{image_dir.split('/')[-1]}_mobilenetv2.json", "w") as f:
        json.dump(output, f, indent=2)

    end_time = time.time()
    execution_time = end_time - start_time
    print(f"time: {execution_time:.2f}")

    correct = 0
    total = 0
    for i in tqdm(range(len(test_dataset)), desc="test images", unit="image"):
        image, correct_label = test_dataset[i]
        image = image.to(device)

        test_category_neurons = {layer: {} for layer in layers}

        for layer in layers:
            layer_cond = LayerConductance(model, layer)
            attributions = layer_cond.attribute(image.unsqueeze(0), target=correct_label)

            if attributions.dim() == 4:
                channel_conductances = attributions.sum(dim=(2, 3))
            elif attributions.dim() == 2:
                channel_conductances = attributions
            else:
                raise ValueError(f"unexpected attribution dimension: {attributions.dim()}")

            avg_channel_conductances = channel_conductances.mean(dim=0)
            top_neurons = torch.argsort(avg_channel_conductances, descending=True)[:top_n].cpu().numpy()

            for rank, neuron in enumerate(top_neurons):
                test_category_neurons[layer][neuron] = top_n - rank

        weighted_sum = 0
        total_weight = 0
        for idx, layer in enumerate(layers):
            important_neurons = output["important_neurons_list"][f"cate{correct_label}"][idx]
            i = top_n
            for neuron in important_neurons:
                if neuron in test_category_neurons[layer]:
                    weight = test_category_neurons[layer][neuron]
                    weighted_sum += i
                total_weight += i
                i -= 1

        if total_weight > 0:
            weighted_match_percentage = weighted_sum / total_weight
        else:
            weighted_match_percentage = 0

        if weighted_match_percentage >= threshold:
            correct += 1
        total += 1

    accuracy = correct / total
    print(f"accuracy: {accuracy:.4f}")


if __name__ == '__main__':
    model = mobilenet_v2()
    model.classifier[1] = nn.Linear(1280, 2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weight_path_v2 = "current.pth"
    model.load_state_dict(torch.load(weight_path_v2))
    model.to(device)

    torch.manual_seed(114514)

    data_dir = "../data_collection"

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # Normalize RGB images
    ])

    dataset = Dataset(data_dir, transform=transform)

    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2)

    layers = [
        model.features[17].conv[0][0],
        model.classifier[1]
    ]

    layer_names = [
        "model.features[17].conv[0][0]",
        "model.classifier[1]"
    ]

    find_top_neurons(data_dir, train_dataset, test_dataset, model, device, layers,
                     layer_names, top_n=70, num_unique=70, num_shared=0)
    print(f"{data_dir.split('/')[-1]}_mobilenetv2.json")
