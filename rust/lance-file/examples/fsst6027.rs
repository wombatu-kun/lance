// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_array::{ArrayRef, LargeStringArray, RecordBatch, StringArray};
use arrow_schema::{Field, Schema};
use futures::StreamExt;
use lance_core::cache::LanceCache;
use lance_encoding::decoder::{
    DecodeBatchScheduler, DecoderConfig, DecoderPlugins, FilterExpression, create_decode_stream,
};
use lance_encoding::encoder::EncodedBatch;
use lance_encoding::format::metadata::full_zip_layout::Details;
use lance_encoding::format::metadata::{compressive_encoding::Compression, page_layout::Layout};
use lance_encoding::issue6027_set_trial;
use lance_encoding::{BufferScheduler, EncodingsIo};
use lance_file::{
    reader::EncodedBatchReaderExt, version::stable_file_version, versions,
    writer::FileWriterOptions,
};
use lance_io::object_store::ObjectStore;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc::unbounded_channel;

#[cfg(feature = "issue6027_profile")]
mod heap {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    pub struct Counting;
    static LIVE: AtomicUsize = AtomicUsize::new(0);
    static PEAK: AtomicUsize = AtomicUsize::new(0);
    fn add(n: usize) {
        PEAK.fetch_max(LIVE.fetch_add(n, Relaxed) + n, Relaxed);
    }
    pub fn start() -> usize {
        let live = LIVE.load(Relaxed);
        PEAK.store(live, Relaxed);
        live
    }
    pub fn finish(start: usize) -> usize {
        PEAK.load(Relaxed).saturating_sub(start)
    }
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, l: Layout) -> *mut u8 {
            let p = unsafe { System.alloc(l) };
            if !p.is_null() {
                add(l.size());
            }
            p
        }
        unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
            let p = unsafe { System.alloc_zeroed(l) };
            if !p.is_null() {
                add(l.size());
            }
            p
        }
        unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
            LIVE.fetch_sub(l.size(), Relaxed);
            unsafe { System.dealloc(p, l) };
        }
        unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
            let q = unsafe { System.realloc(p, l, n) };
            if !q.is_null() {
                if n >= l.size() {
                    add(n - l.size());
                } else {
                    LIVE.fetch_sub(l.size() - n, Relaxed);
                }
            }
            q
        }
    }
}
#[cfg(feature = "issue6027_profile")]
#[global_allocator]
static ALLOC: heap::Counting = heap::Counting;

async fn scan(e: &EncodedBatch, chunk: u32, expected: Option<&RecordBatch>) -> usize {
    let io = Arc::new(BufferScheduler::new(e.data.clone())) as Arc<dyn EncodingsIo>;
    let filter = FilterExpression::no_filter();
    let mut scheduler = DecodeBatchScheduler::try_new(
        e.schema.as_ref(),
        &e.top_level_columns,
        &e.page_table,
        &Vec::new(),
        e.num_rows,
        Arc::<DecoderPlugins>::default(),
        io.clone(),
        Arc::new(LanceCache::no_cache()),
        &filter,
        &DecoderConfig::default(),
    )
    .await
    .unwrap();
    let (tx, rx) = unbounded_channel();
    scheduler.schedule_range(0..e.num_rows, &filter, tx, io);
    let mut stream =
        create_decode_stream(&e.schema, e.num_rows, chunk, true, false, false, rx, None).unwrap();
    let mut rows = 0;
    let mut batches = 0;
    while let Some(task) = stream.next().await {
        let batch = task.task.await.unwrap();
        if let Some(expected) = expected {
            assert_eq!(
                expected.column(0).slice(rows, batch.num_rows()).as_ref(),
                batch.column(0).as_ref()
            );
        }
        rows += batch.num_rows();
        batches += 1;
        std::hint::black_box(batch);
    }
    assert_eq!(rows as u64, e.num_rows);
    assert_eq!(batches, rows.div_ceil(chunk as usize));
    batches
}

const ROOT: &str = "/tmp/lance-6027-results/fsst";

fn input(name: &str, bits: u32) -> RecordBatch {
    let rows = std::fs::read_to_string(format!(
        "{ROOT}/{}.txt",
        if name == "edge" { "guide" } else { name }
    ))
    .unwrap();
    let strings: Vec<_> = rows
        .lines()
        .enumerate()
        .map(|(i, s)| {
            if name == "edge" && (i % 131 == 0 || i == 63) {
                None
            } else if name == "edge" && (i % 29 == 0 || i == 64) {
                Some("")
            } else {
                Some(s)
            }
        })
        .collect();
    let col: ArrayRef = match bits {
        32 => Arc::new(StringArray::from(strings)),
        64 => Arc::new(LargeStringArray::from(strings)),
        _ => unreachable!(),
    };
    let field = Field::new("text", col.data_type().clone(), name == "edge");
    assert!(field.metadata().is_empty());
    RecordBatch::try_new(Arc::new(Schema::new(vec![field])), vec![col]).unwrap()
}

fn open_file(name: &str, bits: u32) -> EncodedBatch {
    let bytes = std::fs::read(format!("{ROOT}/{name}-{bits}.lance")).unwrap();
    EncodedBatch::try_from_self_described_lance(bytes.into()).unwrap()
}

fn check_layout(encoded: &EncodedBatch, bits: u32) -> (usize, usize) {
    assert_eq!(encoded.page_table.len(), 1);
    let pages = &encoded.page_table[0].page_infos;
    assert_eq!(pages.len(), 1);
    let Some(Layout::FullZipLayout(layout)) = &pages[0].encoding.as_structural().layout else {
        panic!("actual page did not use full-zip");
    };
    assert_eq!(layout.details, Some(Details::BitsPerOffset(bits)));
    let Some(Compression::Fsst(fsst)) = layout
        .value_compression
        .as_ref()
        .and_then(|c| c.compression.as_ref())
    else {
        panic!("actual full-zip page did not select FSST");
    };
    assert!(matches!(
        fsst.values.as_ref().and_then(|v| v.compression.as_ref()),
        Some(Compression::Variable(_))
    ));
    let header = u64::from_ne_bytes(fsst.symbol_table[..8].try_into().unwrap());
    assert_ne!(
        header & (1 << 24),
        0,
        "file describes FSST but symbol substitution is disabled"
    );
    let symbols = (header & 255) as usize;
    assert!(symbols > 0);
    (symbols, encoded.data.len())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let command = args[1].as_str();
    let name = args[2].as_str();
    let bits: u32 = args[3].parse().unwrap();
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .unwrap();
    let original = input(name, bits);
    let rows = original.num_rows();
    let chunks = [64, 1024, rows as u32];
    if command == "prepare" {
        rt.block_on(async {
            let (store, dir) = ObjectStore::from_uri(ROOT).await.unwrap();
            let file = dir.join(format!("{name}-{bits}.lance"));
            let object_writer = store.create(&file).await.unwrap();
            let mut writer = versions::create_writer(
                stable_file_version(),
                object_writer,
                original.schema().as_ref().try_into().unwrap(),
                FileWriterOptions::default(),
            )
            .unwrap();
            writer.write_batch(&original).await.unwrap();
            writer.finish().await.unwrap();
        });
    }
    let encoded = open_file(name, bits);
    let (symbols, file_size) = check_layout(&encoded, bits);
    assert_eq!(encoded.num_rows as usize, rows);
    for arm in [false, true] {
        issue6027_set_trial(arm);
        for &chunk in &chunks {
            rt.block_on(scan(&encoded, chunk, Some(&original)));
        }
    }
    drop(original);
    if command == "prepare" {
        println!(
            "{name} bits={bits} rows={rows} version={:?} pages=1 layout=fullzip codec=fsst symbols={symbols} active=true file_bytes={file_size} verified=both_arms_all_rows",
            stable_file_version()
        );
        return;
    }
    let group: usize = args[4].parse().unwrap();
    let aa = args[5] == "aa";
    let repetitions: usize = if cfg!(feature = "issue6027_profile") {
        3
    } else if name == "guide" {
        72
    } else {
        12
    };
    for j in 0..chunks.len() {
        let chunk = chunks[(j + group) % chunks.len()];
        for phase in 0..2 {
            let label = (phase + group + j) % 2;
            let trial = label == 1 && !aa;
            issue6027_set_trial(trial);
            // Keep warm-up work, validation, and file reads outside the timed samples.
            rt.block_on(scan(&encoded, chunk, None));
            #[cfg(feature = "issue6027_profile")]
            let base_heap = {
                lance_encoding::issue6027::take();
                heap::start()
            };
            let start = Instant::now();
            let batches = rt.block_on(async {
                let mut count = 0;
                for _ in 0..repetitions {
                    count += scan(&encoded, chunk, None).await;
                }
                count
            });
            let ns = start.elapsed().as_nanos() as u64;
            let (calls, bytes, peak) = {
                #[cfg(feature = "issue6027_profile")]
                {
                    let (calls, bytes, _) = lance_encoding::issue6027::take();
                    (calls, bytes, heap::finish(base_heap))
                }
                #[cfg(not(feature = "issue6027_profile"))]
                {
                    (0u64, 0u64, 0usize)
                }
            };
            #[cfg(feature = "issue6027_profile")]
            {
                let expected = if chunk as usize == rows || trial {
                    0
                } else {
                    batches
                } as u64;
                assert_eq!(calls, expected);
                if expected > 0 {
                    assert_eq!(
                        bytes,
                        ((rows * repetitions + batches) * (bits as usize / 8)) as u64
                    )
                } else {
                    assert_eq!(bytes, 0)
                }
            }
            println!(
                "{name},{bits},{rows},{chunk},{group},{label},{aa},{repetitions},{batches},{ns},{calls},{bytes},{peak}"
            );
        }
    }
}
