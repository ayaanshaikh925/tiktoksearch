import pyarrow.parquet as pq
import pyarrow.compute as pc
import pyarrow as pa
from huggingface_hub import HfFileSystem


folder = "datasets/datasocial/tiktok-5.6B-videos/data"
start_file_index = 10
end_file_index = 15
caption_keyword = "foryou"
filter_column_name = "caption"

def get_first_table(path, filter):
    fs = HfFileSystem()
    #filter = (pc.field("caption") != "") & (pc.list_value_length(pc.field("hashtags")) > 0)
    table = pq.read_table(path, filesystem=fs, filters=filter)
    return table

def filter_by_keyword(table,filter):
    #filter2 = pc.match_substring(table["caption"], "foryou")
    table2 = table.filter(filter2)
    return table2

if __name__ == '__main__':
    fs = HfFileSystem()
    tables = []
    files = sorted(fs.glob(f"{folder}/*.parquet"))
    for i in range(start_file_index,end_file_index):
        print(files[i])
        initial_filter = (pc.field(filter_column_name) != "") & (pc.list_value_length(pc.field("hashtags")) > 0)
        table = get_first_table(files[i], initial_filter)
        filter2 = pc.match_substring(table[filter_column_name], caption_keyword)
        table2 = filter_by_keyword(table, filter2)
        tables.append(table2)
        print(table2.num_rows)

    new_table = pa.concat_tables(tables)
    print(new_table.num_rows)

