// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("The disk scan benchmark requires Linux page-cache and I/O counters.");
    std::process::exit(1);
}

#[cfg(target_os = "linux")]
fn main() {
    linux::run();
}

#[cfg(target_os = "linux")]
mod linux {
    use arrow_array::{ArrayRef, LargeStringArray, RecordBatch, StringArray};
    use futures::StreamExt;
    use lance_core::cache::LanceCache;
    use lance_encoding::{decoder::DecoderPlugins, issue6027_set_trial};
    use lance_file::reader::{FileReader, FileReaderOptions, FilterExpression};
    use lance_io::{
        ReadBatchParams,
        object_store::ObjectStore,
        scheduler::{ScanScheduler, SchedulerConfig},
        utils::CachedFileSize,
    };
    use object_store::path::Path as ObjectPath;
    use std::{
        fs::File,
        os::{fd::AsRawFd, unix::fs::FileExt},
        sync::Arc,
        time::Instant,
    };

    const FIXTURES: &str = "/tmp/lance-6027-results/fsst";

    struct CacheCheck {
        file: File,
        len: usize,
        page: usize,
        states: Vec<u8>,
        buffer: Vec<u8>,
    }
    impl CacheCheck {
        fn new(path: &str) -> Self {
            let file = File::open(path).unwrap();
            file.sync_data().unwrap();
            let len = file.metadata().unwrap().len() as usize;
            let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap();
            Self {
                file,
                len,
                page,
                states: vec![0; len.div_ceil(page)],
                buffer: vec![0; len],
            }
        }
        fn resident(&mut self) -> usize {
            let addr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    self.len,
                    libc::PROT_NONE,
                    libc::MAP_PRIVATE,
                    self.file.as_raw_fd(),
                    0,
                )
            };
            assert_ne!(addr, libc::MAP_FAILED);
            let rc = unsafe { libc::mincore(addr, self.len, self.states.as_mut_ptr()) };
            assert_eq!(unsafe { libc::munmap(addr, self.len) }, 0);
            assert_eq!(rc, 0, "mincore failed: {}", std::io::Error::last_os_error());
            self.states.iter().filter(|v| *v & 1 != 0).count()
        }
        fn prepare(&mut self, cold: bool) -> usize {
            if cold {
                for _ in 0..16 {
                    let rc = unsafe {
                        libc::posix_fadvise(self.file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED)
                    };
                    assert_eq!(rc, 0, "fadvise {:?}", std::io::Error::from_raw_os_error(rc));
                    if self.resident() == 0 {
                        return 0;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                panic!("file still resident before cold scan");
            } else {
                let pages = self.resident();
                if pages == self.states.len() {
                    return pages;
                }
                self.file.read_exact_at(&mut self.buffer, 0).unwrap();
                let pages = self.resident();
                assert_eq!(pages, self.states.len());
                pages
            }
        }
    }
    fn read_bytes() -> u64 {
        let counters = std::fs::read_to_string("/proc/self/io").unwrap();
        counters
            .lines()
            .find_map(|l| l.strip_prefix("read_bytes: "))
            .unwrap()
            .parse()
            .unwrap()
    }

    async fn full_scan(
        scheduler: &Arc<ScanScheduler>,
        path: &ObjectPath,
        chunk: u32,
        rows: usize,
        reference: Option<&ArrayRef>,
    ) {
        let file = scheduler
            .open_file(path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let reader = FileReader::try_open(
            file,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let mut stream = reader
            .read_stream(
                ReadBatchParams::RangeFull,
                chunk,
                1,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap();
        let mut position = 0;
        let mut batches = 0;
        while let Some(batch) = stream.next().await {
            let batch: RecordBatch = batch.unwrap();
            if let Some(column) = reference {
                assert_eq!(
                    batch.column(0).as_ref(),
                    column.slice(position, batch.num_rows()).as_ref()
                );
            }
            position += batch.num_rows();
            batches += 1;
            std::hint::black_box(batch);
        }
        assert_eq!(position, rows);
        assert_eq!(batches, rows.div_ceil(chunk as usize));
    }

    pub(super) fn run() {
        let args: Vec<_> = std::env::args().collect();
        let corpus = &args[1];
        let bits: u32 = args[2].parse().unwrap();
        let group: usize = args[3].parse().unwrap();
        let mode = &args[4];
        let repeats: usize = args[5].parse().unwrap();
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();
        let name = format!("{corpus}-{bits}.lance");
        let (store, dir) = rt.block_on(ObjectStore::from_uri(FIXTURES)).unwrap();
        let path = dir.join(name.as_str());
        let config = SchedulerConfig::max_bandwidth(&store);
        let scheduler = rt.block_on(async { ScanScheduler::new(store, config) });
        let paragraphs = std::fs::read_to_string(format!("{FIXTURES}/{corpus}.txt")).unwrap();
        let lines: Vec<_> = paragraphs.lines().collect();
        let arr: ArrayRef = match bits {
            32 => Arc::new(StringArray::from_iter_values(lines.iter().copied())),
            64 => Arc::new(LargeStringArray::from_iter_values(lines.iter().copied())),
            _ => panic!(),
        };
        let rows = arr.len();
        let chunks = [64, 1024, rows as u32];
        let mut check = CacheCheck::new(&format!("{FIXTURES}/{name}"));
        for arm in [false, true] {
            issue6027_set_trial(arm);
            for &chunk in &chunks {
                #[cfg(feature = "issue6027_profile")]
                lance_encoding::issue6027::take();
                rt.block_on(full_scan(&scheduler, &path, chunk, rows, Some(&arr)));
                #[cfg(feature = "issue6027_profile")]
                {
                    let (calls, bytes, _) = lance_encoding::issue6027::take();
                    let n = if chunk as usize == rows || arm {
                        0
                    } else {
                        rows.div_ceil(chunk as usize)
                    };
                    assert_eq!(calls, n as u64);
                    assert_eq!(
                        bytes,
                        if n == 0 {
                            0
                        } else {
                            ((rows + n) * (bits as usize / 8)) as u64
                        }
                    );
                    println!(
                        "verified {corpus} {bits} {chunk} trial={arm} copies={calls} bytes={bytes} rows={rows}"
                    );
                }
            }
        }
        drop(arr);
        drop(lines);
        drop(paragraphs);
        for k in 0..6 {
            let combo = (k + group) % 6;
            let chunk = chunks[combo / 2];
            let cold = combo % 2 == 0;
            for rep in 0..repeats {
                for step in 0..2 {
                    let label = (step + rep + group + combo) % 2;
                    issue6027_set_trial(label == 1 && mode == "ab");
                    let resident = check.prepare(cold);
                    let before = read_bytes();
                    let start = Instant::now();
                    rt.block_on(full_scan(&scheduler, &path, chunk, rows, None));
                    let ns = start.elapsed().as_nanos();
                    let physical = read_bytes() - before;
                    let floor = (check.page * check.states.len()) as u64;
                    if cold {
                        assert!(
                            physical >= floor,
                            "cold {corpus}/{bits}: {physical} bytes, expected at least {floor}"
                        )
                    } else {
                        assert_eq!(physical, 0, "warm scan initiated storage I/O")
                    }
                    println!(
                        "{corpus},{bits},{rows},{chunk},{cold},{group},{mode},{rep},{step},{label},{ns},{resident},{},{physical},{}",
                        check.states.len(),
                        check.len
                    );
                }
            }
        }
    }
}
