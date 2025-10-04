from cs336_basics.optimizer import *
from cs336_basics.unites import *
from tests.adapters import run_train_bpe, find_chunk_boundaries

# found boundary将文件分成了 n 个区间
# 将 n 个区间 发给 Dataloader
    # Dataloader 根据work的数量 T, 将每一份区间分配给对应的Work
    # Worker就迭代地读取这个文件

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

class MyIterableDataset(torch.utils.data.IterableDataset):
    def __init__(self, fname, sample_length, chunks, tokenizer_info_path, device = None):
        # sample_length: the time length of each sample
        super(MyIterableDataset).__init__()
        self.fname = fname 
        self.chunks = chunks
        self.device = device

        # TODO: construct tokenizer from file

        self.bpe_tokenizer = BPETokenizer.from_files(
            BPETokenizer,
            tokenizer_info_path["vocab_filepath"],
            tokenizer_info_path["merges_filepath"],
            tokenizer_info_path["special_tokens"],
        )

        self.sample_length = sample_length

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        print(f"worker info: {worker_info}")
        if worker_info is None:  # single-process data loading, return the full iterator
            process_chunks = self.chunks
        else:  # in a worker process
            # split workload
            process_chunks = [item for idx, item in enumerate(self.chunks) if idx % worker_info.num_workers == worker_info.id]
        with open(file=self.fname, mode="rb") as f:
            for start, end in process_chunks:
                print(f"---process [{start}, {end}]")
                f.seek(start)
                chunk_raw_content = f.read(end - start).decode('utf-8', errors="ignore")
                storyies = re.split("|".join(self.bpe_tokenizer.special_tokens), chunk_raw_content)
                for story_idx, story in enumerate(storyies):
                    story_encoded = self.bpe_tokenizer.encode(story)
                    i = 0
                    while i + 1 + self.sample_length < len(story_encoded):
                        x, y = (story_encoded[i : i+self.sample_length],
                            story_encoded[i+1 : i+1+self.sample_length])

                        # print(f"story_idx: {story_idx}, i = {i}. X...Y...")
                        # print(f"X = {str(self.bpe_tokenizer.decode(x))}")
                        # print(f"Y = {self.bpe_tokenizer.decode(y)}")
                        while True:
                            yield  torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)
                        i += self.sample_length

                # content_list = re.split(, chunk)
                # step_range_size = 4096
                # step_range_start, step_range_end = start, start + step_range_size

                # while step_range_end <= end:
                #     print(f" worker {worker_info.id if worker_info else -1} prefetching {step_range_start}-{step_range_end}")
                #     chunk_content = f.read(step_range_end - step_range_start).decode("utf-8", errors="ignore")
                #     # content_list = re.split("|".join(special_tokens), chunk)
                #     encoded_by_tokenizer = self.bpe_tokenizer.encode(chunk_content)
                #     encoded_by_tokenizer = torch.Tensor(encoded_by_tokenizer).to(torch.long) # .to(device=self.device)
                    
                #     i = 0
                #     while i + self.sample_length + 1 < len(encoded_by_tokenizer):
                #         x, y = (encoded_by_tokenizer[i : i+self.sample_length],
                #             encoded_by_tokenizer[i+1 : i+1+self.sample_length])
                #         print(f"X = {self.bpe_tokenizer.decode(x.numpy().tolist())}")
                #         print(f"Y = {self.bpe_tokenizer.decode(y.numpy().tolist())}")
                #         yield  x, y
                #         i += self.sample_length
                #     # for i in range(len(encoded_by_tokenizer) - self.sample_length):
                #     #     yield (encoded_by_tokenizer[i : i+self.sample_length],
                #     #         encoded_by_tokenizer[i+1 : i+1+self.sample_length])
                #     step_range_start, step_range_end = step_range_end, step_range_end + step_range_size

def train():
    # train bpe_tokenizer
    input_path="/home/featurize/assignment1-basics/tests/fixtures/tinystories_sample_5M.txt"
    special_tokens = ["<|endoftext|>"]
    vocabulary, merges = run_train_bpe(
        input_path=input_path,
        vocab_size = 1e4,
        special_tokens=special_tokens,
    )

    bep_tokenizer = get_tokenizer(
        vocab=vocabulary,
        merges=merges,
        special_tokens=special_tokens
    )
    # === 
    # Dataloader ?
    # pass 

from pathlib import Path
import json

OUTPUT_DIR = "/home/featurize/assignment1-basics/output_speedup"
import multiprocessing as mp

if __name__=="__main__":
    mp.set_start_method('spawn', force=True)  # 或者 'fork'
    special_tokens=["<|endoftext|>"]

    # input_path="/home/featurize/assignment1-basics/data/TinyStoriesV2-GPT4-train.txt"
    input_path="/home/featurize/assignment1-basics/data/TinyStoriesV2-GPT4-valid.txt"

    input_file_path = Path(input_path)
    input_file_path_Gsize = input_file_path.stat().st_size / (1024 * 1024 * 1024)
    num_process = int(input_file_path_Gsize * 20) +  1 # 50M 1 process
    is_small_file = input_file_path_Gsize < 0.2 # 0.2G small file # by profile, communicate cost 0.2s, 200M file processing time 0.2s
    
    with open(file=input_path, mode = "rb") as f:
        boundaries = find_chunk_boundaries(f, num_process * 10, split_special_token=[t.encode('utf-8') for t in special_tokens][0])

    tokenizer_info_path = dict(
        vocab_filepath = "TinyStoriesV2-GPT4-train.vocab.pkl",
        merges_filepath = "TinyStoriesV2-GPT4-train.merges.pkl",
        special_tokens = special_tokens,
    )
    bpe_tokenizer = BPETokenizer.from_files(
        BPETokenizer,
        tokenizer_info_path["vocab_filepath"],
        tokenizer_info_path["merges_filepath"],
        tokenizer_info_path["special_tokens"],
    )
    context_length = 32
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    print(f"using device: {device}")
    md = MyIterableDataset(
        fname = input_path,
        sample_length=context_length,
        chunks=[[start, end] for start, end in zip(boundaries[:-1], boundaries[1:])],
        tokenizer_info_path=tokenizer_info_path,
        device=device,
    )

    dataloader = torch.utils.data.DataLoader(
        dataset=md,
        batch_size=254,
        # shuffle=True,
        num_workers=8,
        prefetch_factor=4,
        persistent_workers=False,

    )

    # #to view every iterated batch
    # for batch_images, batch_labels in dataloader:
    #     # print(batch_images)
    #     print(f"Batch shape: {len(batch_images)}, Labels: {len(batch_labels)}")
    #     print(batch_images[0].shape, batch_images.shape, batch_labels.shape)
    #     print(batch_images)
    #     break

    LM = Transformer(
        vocab_size=len(bpe_tokenizer.vocab),
        context_length=context_length,
        d_model=32,
        num_layers=3,
        num_heads=4,
        d_ff=64,
        rope_theta=1e4,
    )
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        LM.to(device)
    else:
        LM.to(device)

    opt = AdamW(LM.parameters(), lr=3e-4, weight_decay=0.95, betas=(0.9, 0.95))
    log_list = []
    NUM_EPOCHS = 2
    for epoch in range(NUM_EPOCHS):
        epoch_loss_list = []
        epoch_step_time_list = []
        step_num = 0
        print("re-entering datalader...")
        for x, y in dataloader:
            print("in dataloader")

            # while True:
            iter_start_time = time.time()

            opt.zero_grad()

            opt_step_start_time = time.time()
            pred = LM(x)
            infer_end_time = time.time()

            loss = cross_entropy(pred, y)
            loss.backward()
            opt.step()

            opt_step_end_time = time.time()

            perp = torch.exp(loss)

            epoch_loss_list.append(dict(
                loss = loss,
                perp = perp,
            ))

            if step_num % 100 == 0:
                # evaluate perpelexity
                # 
                print(f"Epoch {epoch}, step: {step_num} step loss: {(loss).cpu().item()} perp: {perp} Time Cost: {opt_step_end_time - opt_step_start_time}")
                prompt = "Hello I'm "
                decoder(prompt=prompt, 
                        model = LM, 
                        tokenizer=bpe_tokenizer, 
                        max_response=50,
                        special_tokens=special_tokens, 
                        context_length=context_length)
            step_num += 1

            if step_num % 1e4 == 0:
                save_info = dict(
                    lm_state = LM.state_dict(),
                    opt_state = opt.state_dict(),
                    epoch = epoch
                )
                torch.save(save_info, f"{OUTPUT_DIR}/tmp_test_E_{epoch}_I_{step_num}.pt")
            iter_end_time = time.time()

            time_info = dict(
                epoch = epoch,
                step = step_num,
                iter_start_time = iter_start_time,
                opt_step_start_time = opt_step_start_time,
                infer_end_time  = infer_end_time,
                opt_step_end_time = opt_step_end_time,
                iter_end_time = iter_end_time,
            )
            epoch_step_time_list.append(time_info)

            # if step_num > 100:
            #     break

        print("running continue")
        save_info = dict(
            lm_state = LM.state_dict(),
            opt_state = opt.state_dict(),
            epoch = epoch
        )
        torch.save(save_info, f"{OUTPUT_DIR}/tmp_test_E_{epoch}_Final.pt")
        total_loss = 0
        epoch_list_float_list = [{k:v.cpu().item() for k, v in item.items()} for item in epoch_loss_list]

        total_loss = sum( [item['loss'] for item in epoch_list_float_list])
        epoch_str_log = (f"Epoch {epoch}, step loss: {(total_loss / len(epoch_loss_list) )}")
        print(epoch_str_log)

        with open(f"{OUTPUT_DIR}/timer_E_{epoch}.json", "w") as wf:
            print("dumping file")
            json.dump(epoch_step_time_list, wf)

        with open(f"{OUTPUT_DIR}/trainer_E_{epoch}.log", "w") as wf:
            epoch_log = dict(
                epoch = epoch,
                step_loss = [item['loss'] for item in epoch_list_float_list],
                step_perplexity = [item['perp'] for item in epoch_list_float_list],
                total_loss = total_loss
            )
            wf.write(json.dumps(epoch_log, indent=4) + "\n")
        print(" Done Writing...")


    del dataloader
    import gc
    gc.collect()
    # bpe_tokenizer = BPETokenizer.from_files(
    #     BPETokenizer,
    #     tokenizer_info_path["vocab_filepath"],
    #     tokenizer_info_path["merges_filepath"],
    #     tokenizer_info_path["special_tokens"],
    # )

    # encoded = bpe_tokenizer.encode("Hello Jack,X This is King")
    # print(encoded)
    # decoded = bpe_tokenizer.decode(encoded)
    # print(decoded)