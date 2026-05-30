def get_name(file_name):
    line_num = 0
    line_content = ""
    with open(file_name, "r") as file:
        for item in file:
            line_num += 1
            line_content = item.strip()
            yield line_num, line_content


input_file = get_name("big_file.txt")
for line_num, line_context in input_file:
    print(line_num, "-", line_context)

