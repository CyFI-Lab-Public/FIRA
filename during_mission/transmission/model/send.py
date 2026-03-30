import socket
import pickle
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2
import json
import re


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


def extract_neurons(model, config_file):
    with open(config_file, 'r') as file:
        config = json.load(file)

    target_layers = config['target_layers']
    important_neurons_list = config['important_neurons_list']
    
    extracted_data = {
        'config_info': {
            'target_layers': target_layers,
            'important_neurons_list': important_neurons_list
        },
        'neuron_data': {}
    }

    for idx, layer_name in enumerate(target_layers):
        if layer_name.startswith('model.'):
            clean_layer_name = layer_name[len('model.'):]
        else:
            clean_layer_name = layer_name
        
        layer_module = get_module_by_name(model, clean_layer_name)
        
        all_neurons_for_layer = set()
        neuron_to_categories = {}
        
        for category, neuron_indices in important_neurons_list.items():
            neurons_for_layer = neuron_indices[idx]
            for neuron_index in neurons_for_layer:
                neuron_index = int(neuron_index)
                all_neurons_for_layer.add(neuron_index)
                
                if neuron_index not in neuron_to_categories:
                    neuron_to_categories[neuron_index] = []
                neuron_to_categories[neuron_index].append(category)
        
        layer_data = {
            'unique_neurons': {},
            'category_mapping': neuron_to_categories
        }
        
        for neuron_index in sorted(all_neurons_for_layer):
            neuron_data = {
                'index': neuron_index,
                'categories': neuron_to_categories[neuron_index]
            }
            
            weight_data = layer_module.weight.data[neuron_index].cpu().numpy()
            neuron_data['weight'] = weight_data.tolist()
            
            if layer_module.bias is not None:
                bias_data = layer_module.bias.data[neuron_index].cpu().numpy()
                neuron_data['bias'] = bias_data.item()
            else:
                neuron_data['bias'] = None
            
            layer_data['unique_neurons'][str(neuron_index)] = neuron_data
        
        extracted_data['neuron_data'][clean_layer_name] = layer_data
    
    return extracted_data


def send_pkl_data(data, udp_target, chunk_size=1024):
    serialized_data = pickle.dumps(data)
    chunks = [serialized_data[i:i + chunk_size] for i in range(0, len(serialized_data), chunk_size)]
    
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    
    for i, chunk in enumerate(chunks):
        header = f"{i + 1}/{len(chunks)}".encode()
        message = header + b";" + chunk
        sock.sendto(message, udp_target)
    
    sock.close()


def main():
    model_path = 'model.pth'
    config_file = 'model.json'
    udp_target = ('localhost', 9999)
    output_dim = 2
    
    model = mobilenet_v2()
    model.classifier[1] = nn.Linear(1280, output_dim)
    model.load_state_dict(torch.load(model_path))
    model.eval()
    
    extracted_data = extract_neurons(model, config_file)
    extracted_data['metadata'] = {
        'model_path': model_path,
        'config_file': config_file,
        'output_dim': output_dim
    }
    
    send_pkl_data(extracted_data, udp_target)


if __name__ == '__main__':
    main()