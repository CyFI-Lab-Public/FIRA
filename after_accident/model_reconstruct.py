import re
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2
import pickle

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_module_by_name(model, layer_name):
    tokens = re.findall(r'\w+|\[\d+\]', layer_name)
    module = model
    for token in tokens:
        if token.startswith('['):
            index = int(token[1:-1])
            module = module[index]
        else:
            module = getattr(module, token)
    return module

def update_model_from_pickle(target_model, pickle_file):
    with open(pickle_file, 'rb') as f:
        extracted_data = pickle.load(f)
    
    neuron_data = extracted_data['neuron_data']
    total_neurons_updated = 0
    
    for layer_name, layer_data in neuron_data.items():
        target_layer = get_module_by_name(target_model, layer_name)
        unique_neurons = layer_data['unique_neurons']
        
        for neuron_idx_str, neuron_info in unique_neurons.items():
            neuron_idx = int(neuron_idx_str)
            
            weight_tensor = torch.tensor(neuron_info['weight'], dtype=target_layer.weight.dtype)
            target_layer.weight.data[neuron_idx] = weight_tensor
            
            if neuron_info['bias'] is not None and target_layer.bias is not None:
                target_layer.bias.data[neuron_idx] = torch.tensor(neuron_info['bias'], dtype=target_layer.bias.dtype)
            
            total_neurons_updated += 1
    
    print(f"Updated {total_neurons_updated} neurons")
    return target_model

target_model_path = "model.pth"
pickle_file_path = "50.pkl"
output_path = "updated_model.pth"
output_dim = 2

target_model = mobilenet_v2()
target_model.classifier[1] = nn.Linear(1280, output_dim)
target_model.load_state_dict(torch.load(target_model_path, map_location=device))
target_model.to(device)

updated_model = update_model_from_pickle(target_model, pickle_file_path)

torch.save(updated_model.state_dict(), output_path)
print(f"{output_path}")