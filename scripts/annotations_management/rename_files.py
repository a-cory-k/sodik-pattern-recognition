import os
import sys
import re


def rename_files(folder_path):
    if not os.path.exists(folder_path):
        print(f"Error: Folder '{folder_path}' does not exist.")
        return

    # Regex to match the pattern: One letter, then digits, then extension
    pattern = re.compile(
        r"^([A-Za-z])(\d+)\.(jpg|jpeg|png|bmp|gif|tiff)$", re.IGNORECASE)

    for filename in os.listdir(folder_path):
        match = pattern.match(filename)
        if match:
            letter = match.group(1)
            number_str = match.group(2)
            extension = match.group(3)

            # Format the new filename
            # Zero padding to 7 digits
            new_number_str = number_str.zfill(7)
            new_filename = f"{letter}_{new_number_str}.{extension}"

            old_file_path = os.path.join(folder_path, filename)
            new_file_path = os.path.join(folder_path, new_filename)

            print(f"Renaming '{filename}' to '{new_filename}'")
            os.rename(old_file_path, new_file_path)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python rename_files.py <folder_path>")
    else:
        folder_to_process = sys.argv[1]
        rename_files(folder_to_process)
