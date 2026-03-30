import idaapi
import idautils
import idc
import json
import os


def ignore(module_name):
    if not module_name:
        return True

    module_name = module_name.strip()

    if "non-virtual thunk to" in module_name:
        return True

    parts = module_name.split('::')
    if any(part.startswith('bool ') or part == 'bool' for part in parts):
        return True
    if any(part.startswith('void ') or part == 'void' for part in parts):
        return True

    return False


def clean_function_name(func_name):
    if "non-virtual thunk to" in func_name:
        func_name = func_name.replace("non-virtual thunk to", "").strip()

    stack = []
    result = []
    for char in func_name:
        if char == '<':
            stack.append('<')
        elif char == '>':
            if stack:
                stack.pop()
        elif not stack:
            result.append(char)
    cleaned_name = ''.join(result)
    cleaned_name = cleaned_name.split('(')[0]
    return cleaned_name.strip()


def demangle_name(name):
    demangled = idc.demangle_name(name, idc.INF_SHORT_DN)
    return demangled if demangled else name


def clean_module_name(module_name):
    if not module_name:
        return module_name

    if "non-virtual thunk to" in module_name:
        module_name = module_name.replace("non-virtual thunk to", "").strip()

    parts = module_name.split('::')
    cleaned_parts = []
    for part in parts:
        if part.startswith('bool '):
            part = part[5:].strip()
        cleaned_parts.append(part)

    return '::'.join(cleaned_parts)


def get_module_name(func_name):
    cleaned_name = clean_function_name(func_name)
    parts = cleaned_name.split('::')

    if not parts:
        return None, None

    clean_part = []
    for part in parts[:-1]:
        if part.startswith('bool '):
            part = part[5:].strip()
        if part:
            clean_part.append(part)

    func = parts[-1]
    if func.startswith('bool '):
        func = func[5:].strip()

    if not clean_part:
        return None, func

    return clean_part, func


def get_function_module():
    func_to_module = {}

    for func_ea in idautils.Functions():
        func_name = demangle_name(idc.get_func_name(func_ea))
        module_parts, func = get_module_name(func_name)

        if module_parts:
            module_path = "::".join(module_parts)
            if not ignore(module_path):
                func_to_module[func_ea] = module_path

    return func_to_module


def get_function_calls(func_ea):
    called_funcs = set()

    for head in idautils.FuncItems(func_ea):
        for xref in idautils.XrefsFrom(head, idaapi.XREF_FAR):
            if xref.type in [idaapi.fl_CN, idaapi.fl_CF]:
                if idc.get_func_attr(xref.to, idc.FUNCATTR_START) == xref.to:
                    called_funcs.add(xref.to)

    return called_funcs


def create_module_graph():
    func_to_module = get_function_module()
    module_graph = {}
    for func_ea in idautils.Functions():
        current_module = func_to_module.get(func_ea)
        if not current_module or ignore(current_module):
            continue

        current_module = clean_module_name(current_module)
        if ignore(current_module):
            continue

        if current_module not in module_graph:
            module_graph[current_module] = {"calls": set()}

        called_funcs = get_function_calls(func_ea)
        for called_ea in called_funcs:
            called_module = func_to_module.get(called_ea)
            if not called_module:
                continue

            called_module = clean_module_name(called_module)
            if (called_module and
                    called_module != current_module and
                    not ignore(called_module) and
                    not called_module.startswith('bool')):
                module_graph[current_module]["calls"].add(called_module)

    cleaned_graph = {}
    for module, data in module_graph.items():
        if not data["calls"]:
            continue
        cleaned_calls = [
            call for call in data["calls"]
            if not ignore(call) and
               not call.startswith('bool') and
               "non-virtual thunk to" not in call
        ]

        if cleaned_calls:
            cleaned_graph[module] = {"calls": cleaned_calls}

    return cleaned_graph


def main():
    module_graph = create_module_graph()

    input_file = idaapi.get_input_file_path()
    output_file = os.path.join(os.path.dirname(input_file),
                               os.path.basename(input_file) + "_module_graph.json")

    with open(output_file, 'w') as f:
        json.dump(module_graph, f, indent=2)

    print(output_file)
    print(len(module_graph))

    total_calls = sum(len(data["calls"]) for data in module_graph.values())
    print(total_calls)


if __name__ == "__main__":
    main()
