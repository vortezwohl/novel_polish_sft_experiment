import pandas as pd
from prompt4py import GeneralTemplate
from datasets import Dataset

from src.model import tokenizer

# max_len = 4096
MAX_BATCH_SIZE = 128
MIN_BATCH_SIZE = 16
GRADIENT_ACCUMULATION_STEPS = 8

full_dataset = pd.read_csv('../data/train_dataset_stage_0_1761899214.41942_size8430.csv').to_dict(orient='records')[:600]
raw_train_set = full_dataset[:500]
raw_test_set = full_dataset[500:]


def format_prompt(origin: str, translation: str) -> str:
    prompt_template = GeneralTemplate()
    prompt_template.role = '你是一个以**巴西**葡萄牙语为母语的小说编辑, 你擅长对葡萄牙语小说进行精修.'
    prompt_template.context = {
        '任务背景': '我们的翻译同事收到了一份原文稿件([原文]), 并对其进行了初步的葡萄牙语翻译([译文]), 但从英文翻译到葡萄牙语的[译文]还是有很多细节对葡萄牙语母语者而言并不流畅地道, 所以现在需要你对[译文]进行精修.'
    }
    prompt_template.input = {
        '原文': '{{origin}}',
        '译文': '{{translation}}'
    }
    prompt_template.objective = '思考如何对[译文]进行精修, 仅输出思考决策过程细节.'
    prompt_template.instruction = '摆在你眼前的有[原文]和[译文], 我需要你深入思考如何对[译文]进行精修.'
    prompt_template.output_format = '<think> ... </think>'
    prompt_template.output_dtype = 'plaintext'
    prompt_template.constraint = '输出以 "<think>" 开始'
    return prompt_template.render(origin=origin, translation=translation, markdown=True)


train_inputs = []
train_labels = []
eval_inputs = []
eval_labels = []

for data in raw_test_set:
    eval_inputs.append(format_prompt(origin=data['origin'], translation=data['translation']))
    eval_labels.append(data['polish_cot'])

for data in raw_train_set:
    train_inputs.append(format_prompt(origin=data['origin'], translation=data['translation']))
    train_labels.append(data['polish_cot'])

print('Train size: ', len(train_inputs))
print('Test size: ', len(eval_inputs))

tokenized_train_inputs = tokenizer(
    train_inputs,
    padding='longest',
    # max_length=max_len,
    truncation=True,
    return_tensors="pt"
)
tokenized_train_labels = tokenizer(
    train_labels,
    padding='longest',
    # max_length=max_len,
    truncation=True,
    return_tensors="pt"
)
tokenized_eval_inputs = tokenizer(
    eval_inputs,
    padding='longest',
    # max_length=max_len,
    truncation=True,
    return_tensors="pt"
)
tokenized_eval_labels = tokenizer(
    eval_labels,
    padding='longest',
    # max_length=max_len,
    truncation=True,
    return_tensors="pt"
)

train_dataset_raw = {
    'input_ids': tokenized_train_inputs['input_ids'],
    'attention_mask': tokenized_train_inputs['attention_mask'],
    'labels': tokenized_train_labels['input_ids']
}
eval_dataset_raw = {
    'input_ids': tokenized_eval_inputs['input_ids'],
    'attention_mask': tokenized_eval_inputs['attention_mask'],
    'labels': tokenized_eval_labels['input_ids']
}

train_dataset = Dataset.from_dict(train_dataset_raw)
eval_dataset = Dataset.from_dict(eval_dataset_raw)
