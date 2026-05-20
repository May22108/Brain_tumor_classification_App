import h5py
import json

model_path = "brain_tumor_final_model.h5"

print("Opening model file...")
with h5py.File(model_path, "r+") as f:
       if "model_config" in f.attrs:
           # Read the internal architecture configuration
           config = json.loads(f.attrs["model_config"].encode("utf-8"))

           # Recursive function to find and delete 'quantization_config'
           def remove_quantization(obj):
               if isinstance(obj, dict):
                   obj.pop("quantization_config", None)
                   for key, value in obj.items():
                       remove_quantization(value)
               elif isinstance(obj, list):
                   for item in obj:
                       remove_quantization(item)

           remove_quantization(config)

           # Save the cleaned config back into the h5 file
           f.attrs["model_config"] = json.dumps(config).encode("utf-8")
           print("Successfully removed 'quantization_config'!")
       else:
           print("Could not find model_config in attributes. Is the file path correct?")