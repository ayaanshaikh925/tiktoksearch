import pyarrow.parquet as pq
import pyarrow.compute as pc
import pyarrow as pa
from huggingface_hub import HfFileSystem
import sys

folder = "datasets/datasocial/tiktok-5.6B-videos/data"
start_file_index = 10
end_file_index = 15

column_types = {"caption": "string", "hashtags": "list"}
keywords = {}
def validate_args():
    for i in range(1,len(sys.argv), 2):
        if sys.argv[i] not in column_types:
            print(f"Invalid Column: {sys.argv[i]}")
            sys.exit()

def validate_arg_values():
    for i in range(2,len(sys.argv), 2):
        print(f"Invalid args values: {sys.argv[i]}")

caption_keyword = sys.argv[2]
filter_column_name = sys.argv[1]



def parse_args():
    for i in range(1,len(sys.argv), 2):
        if sys.argv[i] in column_types and sys.argv[i+1] not in column_types:
            keywords[sys.argv[i]] = sys.argv[i+1].split(",")

def create_filters(table):
    filter = None
    for column,column_values in keywords.items():
        col = table[column]
        if column_types[column] == "string":
            filter = pc.match_substring(col, column_values[0])
            for i in range(1,len(column_values)):
                filter =  pc.or_(filter, pc.match_substring(col, column_values[i]))

        if column_types[column] == "hashtags":
            filter = pc.match_substring(col, column_values[0])
            for i in range(1,len(column_values)):
                filter =  pc.or_(filter, pc.match_substring(col, column_values[i]))
    return filter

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
    print(sys.argv)
    validate_args()
    validate_arg_values()
    parse_args()
    print(keywords)
    fs = HfFileSystem()
    tables = []
    files = sorted(fs.glob(f"{folder}/*.parquet"))
    for i in range(start_file_index,end_file_index):
        print(files[i])
        #initial_filter = (pc.field(filter_column_name) != "") & (pc.list_value_length(pc.field("hashtags")) > 0)
        initial_filter = (pc.field(filter_column_name) != "") & (pc.list_value_length(pc.field("hashtags")) > 0)
        table = get_first_table(files[i], initial_filter)
        # filter2 = pc.match_substring(table[filter_column_name], caption_keyword)
        filter2= create_filters(table)
        table2 = filter_by_keyword(table, filter2)
        tables.append(table2)
        print(table2.num_rows)

    new_table = pa.concat_tables(tables)
    print(new_table.num_rows)

