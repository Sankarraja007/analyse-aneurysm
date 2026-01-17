import pydicom
import numpy as np
import os
import sys

def convert_dicom_series_to_npy(dicom_folder_path, output_npy_path):
    """
    Reads a folder of DICOM files, sorts them, applies rescaling,
    and saves the resulting 3D volume as a single .npy file.
    """
    if not os.path.isdir(dicom_folder_path):
        print(f"Error: Provided path is not a directory: {dicom_folder_path}")
        return

    print(f"Reading DICOM files from: {dicom_folder_path}...")
    
    # Read all DICOM files from the folder
    dcm_files = [pydicom.dcmread(os.path.join(dicom_folder_path, f))
                 for f in os.listdir(dicom_folder_path) if f.endswith('.dcm')]

    if not dcm_files:
        print("Error: No .dcm files found in the directory.")
        return
        
    # Sort slices by InstanceNumber to ensure correct anatomical order
    dcm_files.sort(key=lambda x: int(x.InstanceNumber))

    # Apply RescaleSlope and RescaleIntercept to get standardized values
    slices_rescaled = []
    for ds in dcm_files:
        arr = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        arr = arr * slope + intercept
        slices_rescaled.append(arr)
    
    # Stack the 2D slices into a 3D volume
    volume = np.stack(slices_rescaled)
    
    print(f"Volume created with shape (slices, height, width): {volume.shape}")

    # Save the 3D volume as a .npy file
    np.save(output_npy_path, volume)
    print(f"Successfully saved volume to: {output_npy_path}")

if __name__ == '__main__':
    # --- USAGE ---
    # This script takes two command-line arguments:
    # 1. Path to the folder containing your downloaded DICOM files.
    # 2. The desired output filename for the .npy file.
    #
    # Example command from your terminal:
    # python convert_dicom_to_npy.py "D:/Project1/rsna-data/series/1.2.826..." "brain_scan_01.npy"

    if len(sys.argv) != 3:
        print("Usage: python convert_dicom_to_npy.py <path_to_dicom_folder> <output_filename.npy>")
        sys.exit(1)
        
    input_folder = sys.argv[1]
    output_file = sys.argv[2]
    
    convert_dicom_series_to_npy(input_folder, output_file)