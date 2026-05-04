import json

# Load both files
with open('cow.json', 'r') as f:
    cow_data = json.load(f)

with open('buffalo.json', 'r') as f:
    buffalo_data = json.load(f)

# Merge the dictionaries
# Note: If a breed name exists in both, the buffalo entry will overwrite the cow entry
breed_info = {**cow_data, **buffalo_data}

# Save the combined knowledge base
with open('breed_info.json', 'w') as f:
    json.dump(breed_info, f, indent=4)

print(f"Successfully merged {len(breed_info)} total breeds into breed_info.json")