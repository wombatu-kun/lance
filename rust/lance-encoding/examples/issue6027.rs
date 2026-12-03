// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_array::{ArrayRef, BinaryArray, LargeBinaryArray, RecordBatch};
use arrow_schema::{Field, Schema};
use futures::StreamExt;
use lance_core::cache::LanceCache;
use lance_encoding::decoder::{
    DecodeBatchScheduler, DecoderConfig, DecoderPlugins, FilterExpression, create_decode_stream,
};
use lance_encoding::encoder::{EncodedBatch, EncodingOptions, encode_batch};
use lance_encoding::format::metadata::{compressive_encoding::Compression, page_layout::Layout};
use lance_encoding::{BufferScheduler, EncodingsIo};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc::unbounded_channel;
#[path = "issue6027_common/mod.rs"]
mod common;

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

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let codec = args[1].as_str();
    let bits: u32 = args[2].parse().unwrap();
    let rows: usize = args[3].parse().unwrap();
    let width: usize = args[4].parse().unwrap();
    let reps: usize = args[5].parse().unwrap();
    let chunks: Vec<u32> = args[6].split(',').map(|s| s.parse().unwrap()).collect();
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .unwrap();
    let raw: Vec<Vec<u8>> = (0..rows)
        .map(|i| {
            let size = width + i % 11;
            let mut v = Vec::with_capacity(size);
            v.extend_from_slice(&(i as u64).to_le_bytes());
            v.extend((8..size).map(|j| b'a' + ((i / 29 + j % 23) % 26) as u8));
            v
        })
        .collect();
    let col: ArrayRef = match bits {
        32 => Arc::new(BinaryArray::from_iter_values(&raw)),
        64 => Arc::new(LargeBinaryArray::from_iter_values(&raw)),
        _ => panic!("unknown width"),
    };
    drop(raw);
    let field =
        Field::new("payload", col.data_type().clone(), false).with_metadata(HashMap::from([
            (
                "lance-encoding:structural-encoding".into(),
                "fullzip".into(),
            ),
            ("lance-encoding:compression".into(), codec.into()),
        ]));
    let auto = codec == "auto";
    let field = if auto {
        field.with_metadata(HashMap::new())
    } else {
        field
    };
    let options = if auto {
        EncodingOptions::default()
    } else {
        EncodingOptions {
            cache_bytes_per_column: 128 << 20,
            max_page_bytes: 128 << 20,
            ..Default::default()
        }
    };
    let batch = RecordBatch::try_new(Arc::new(Schema::new(vec![field])), vec![col]).unwrap();
    let schema =
        Arc::new(lance_core::datatypes::Schema::try_from(batch.schema().as_ref()).unwrap());
    let encoded = rt
        .block_on(encode_batch(
            &batch,
            schema,
            common::encoding_strategy(common::BenchEncoding::StructuralU32).as_ref(),
            &options,
        ))
        .unwrap();
    let pages = &encoded.page_table[0].page_infos;
    assert_eq!(pages.len(), 1, "fixture must use a single full-zip page");
    let Some(Layout::FullZipLayout(layout)) = &pages[0].encoding.as_structural().layout else {
        panic!("expected fullzip")
    };
    let desc = layout
        .value_compression
        .as_ref()
        .unwrap()
        .compression
        .as_ref()
        .unwrap();
    let actual = match desc {
        Compression::Variable(_) => "none".to_string(),
        Compression::Fsst(_) => "fsst".to_string(),
        Compression::General(g) => match g.compression.as_ref().unwrap().scheme() {
            lance_encoding::format::metadata::CompressionScheme::CompressionAlgorithmLz4 => {
                "lz4".to_string()
            }
            lance_encoding::format::metadata::CompressionScheme::CompressionAlgorithmZstd => {
                "zstd".to_string()
            }
            scheme => panic!("unexpected general scheme {scheme:?}"),
        },
        _ => panic!("unexpected codec {desc:?}"),
    };
    assert_eq!(
        if auto { "zstd" } else { codec },
        actual,
        "fixture must exercise the selected codec"
    );
    for &chunk in &chunks {
        rt.block_on(scan(&encoded, chunk, Some(&batch)));
    }
    drop(batch);
    for rep in 0..reps {
        for i in 0..chunks.len() {
            let chunk = chunks[(i + rep) % chunks.len()];
            #[cfg(feature = "issue6027_profile")]
            let start_heap = {
                lance_encoding::issue6027::take();
                heap::start()
            };
            let start = Instant::now();
            let batches = rt.block_on(scan(&encoded, chunk, None));
            let ns = start.elapsed().as_nanos();
            let (calls, bytes, helper_ns, peak) = {
                #[cfg(feature = "issue6027_profile")]
                {
                    let (calls, bytes, nanos) = lance_encoding::issue6027::take();
                    (calls, bytes, nanos, heap::finish(start_heap))
                }
                #[cfg(not(feature = "issue6027_profile"))]
                {
                    (0_u64, 0_u64, 0_u64, 0_usize)
                }
            };
            #[cfg(feature = "issue6027_profile")]
            {
                let expected = if chunk as usize >= rows
                    || (lance_encoding::issue6027_trial()
                        && (matches!(actual.as_str(), "lz4" | "zstd")
                            || matches!(desc, Compression::Fsst(fsst) if u64::from_ne_bytes(fsst.symbol_table[..8].try_into().unwrap()) & (1 << 24) != 0)))
                {
                    0
                } else {
                    batches
                };
                assert_eq!(calls, expected as u64);
                assert_eq!(
                    bytes,
                    if expected == 0 {
                        0
                    } else {
                        ((rows + batches) * (bits as usize / 8)) as u64
                    }
                );
            }
            println!(
                "{codec},{bits},{rows},{width},{rep},{chunk},{batches},{ns},{calls},{bytes},{helper_ns},{peak}"
            );
        }
    }
}
