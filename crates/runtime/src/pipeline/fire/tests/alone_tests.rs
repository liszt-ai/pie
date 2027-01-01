//! A fire's units against a small device pool, through [`reserve`] and
//! the planner's grant as a pass asks it: a unit is one KV working set's
//! lanes, with every page they read and write (what they share counted).
//! Over-demand is served slower; only a unit past the whole device is
//! refused, by name and at once.
use super::lifecycle_tests::TestContext;
use super::*;
use crate::store::kv::page_table::WorkingSetId;
use crate::store::registry::Stores;

const PAGE: u32 = 4;

/// A device of `pages` pages, a planner the test's process asks (on an
/// engine slot of its own, `engine`), and that process.
fn device(engine: usize, pages: usize) -> (usize, Stores, TestContext) {
    let model = crate::store::registry::register_model(PAGE, &[pages], &[1]);
    let stores = crate::store::registry::get(model, 0);
    let planner = crate::planner::ResidencyPlanner::new(Arc::new(
        crate::planner::RegistryPool::new(model, 0, false),
    ));
    crate::planner::init_planner(0, engine, planner);
    let pid = uuid::Uuid::new_v4();
    crate::planner::place(pid, engine);
    let planner = crate::planner::planner_of(pid).expect("installed");
    planner.register(pid);
    planner.note_admitted(pid);
    let ctx = TestContext {
        id: pid,
        resources: wasmtime::component::ResourceTable::new(),
    };
    (model, stores, ctx)
}

/// A fresh set of `stores` reserving `pages` pages, the first `held`
/// of them written and mapped on the device.
fn set(model: usize, stores: &Stores, pages: u64, held: u64) -> KvWorkingSet {
    let mut kv = stores.kv.lock();
    let ws: WorkingSetId = kv.create_working_set();
    kv.reserve(ws, pages).unwrap();
    if held > 0 {
        let indexes: Vec<u64> = (0..held).collect();
        let need = kv.write_demand(ws, &indexes).unwrap();
        let mut granted = kv.reserve_device_pages(need).unwrap();
        let prepared = kv
            .prepare_write_reserved(ws, &indexes, &mut granted)
            .unwrap();
        let commits: Vec<_> = (0..held)
            .map(|_| crate::store::kv::write::PageCommit {
                token_hashes: Vec::new(),
                page_hash: None,
            })
            .collect();
        let seq = kv.publish_prepared(prepared, &commits).unwrap();
        kv.settle(seq);
    }
    KvWorkingSet::new(model, 0, ws, PAGE)
}

/// One fire writing `spans` (in pages), a set each, as a pass's lanes.
async fn fire(
    ctx: &mut TestContext,
    model: usize,
    stores: &Stores,
    sets: &[(&KvWorkingSet, std::ops::Range<u64>)],
) -> Result<Reserved, String> {
    let sets: Vec<(&KvWorkingSet, Written)> = sets
        .iter()
        .map(|(set, span)| (*set, Written::Span(span.clone(), span.end)))
        .collect();
    let failure = PipelineFailure::default();
    let none = || Ok(rs::RsPlan::Groups(Vec::new()));
    let id = uuid::Uuid::new_v4();
    let asked = reserve(ctx, (model, 0), stores, id, &failure, &sets, &[], &[], none);
    tokio::time::timeout(std::time::Duration::from_secs(5), asked)
        .await
        .expect("answered at once, never parked")
}

/// A lane whose rows alone are past the whole device is refused at
/// its submit, by name, and the planner is never asked to hold it.
#[tokio::test(flavor = "current_thread")]
async fn a_lane_past_the_device_alone_is_refused_at_submit() {
    let (model, stores, mut ctx) = device(92, 8);
    let lane = set(model, &stores, 9, 0);
    let refused = fire(&mut ctx, model, &stores, &[(&lane, 0..9)])
        .await
        .err()
        .expect("nine pages of eight");
    assert!(
        refused.contains("device memory can never hold this need: 9 pages")
            && refused.contains("past the whole 8-page device pool"),
        "{refused}"
    );
    let planner = crate::planner::planner_of(ctx.id).unwrap();
    assert!(!planner.demand_waits(), "nothing parked");
}

/// A sequence holds its context in tokens: 77 rows of a context of 77 are
/// taken, and the 78th is refused though the last page has room for it.
#[tokio::test(flavor = "current_thread")]
async fn a_context_ends_inside_its_last_page() {
    let (model, mut stores, mut ctx) = device(93, 40);
    stores.context = 77;
    let set = set(model, &stores, 20, 0);
    let mut ask = async |end: u64| {
        let sets = [(&set, Written::Span(0..end.div_ceil(PAGE.into()), end))];
        let failure = PipelineFailure::default();
        let none = || Ok(rs::RsPlan::Groups(Vec::new()));
        let id = uuid::Uuid::new_v4();
        reserve(
            &mut ctx,
            (model, 0),
            &stores,
            id,
            &failure,
            &sets,
            &[],
            &[],
            none,
        )
        .await
        .err()
    };
    assert_eq!(ask(77).await, None);
    let refused = ask(78).await.expect("one past the context");
    assert!(
        refused.contains("[context_length_exceeded]")
            && refused.contains("to 78 tokens, past the 77 tokens one sequence holds"),
        "{refused}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn fork_page_is_held_until_the_copy_retires() {
    let (model, stores, mut ctx) = device(94, 16);
    let parent = set(model, &stores, 4, 2);
    let (fork, source) = {
        let mut kv = stores.kv.lock();
        kv.log_rows(parent.id, 0, &[1, 2, 3, 4, 5, 6][..].into())
            .unwrap();
        kv.fold(parent.id, 6, false).unwrap();
        kv.keep_checkpoint(parent.id, 1, None);
        assert_eq!(kv.cache_ids().len(), 1);
        let source = kv.lookup(parent.id, 1).unwrap().0;
        (parent.forked(kv.fork(parent.id).unwrap()), source)
    };

    let copying = fire(&mut ctx, model, &stores, &[(&fork, 1..2)])
        .await
        .unwrap();
    assert_eq!(copying.copies.0, [source]);
    parent.release();

    let other = set(model, &stores, 1, 0);
    let waiting = fire(&mut ctx, model, &stores, &[(&other, 0..1)])
        .await
        .unwrap();
    assert_ne!(stores.kv.lock().lookup(other.id, 0).unwrap().0, source);

    drop(copying);
    let next = set(model, &stores, 1, 0);
    let _next = fire(&mut ctx, model, &stores, &[(&next, 0..1)])
        .await
        .unwrap();
    assert_eq!(stores.kv.lock().lookup(next.id, 0).unwrap().0, source);
    drop(waiting);
}

/// A set whose suspend freed nothing runs on: the page its fork reads too
/// is not put away under it as the fork is suspended next.
#[test]
fn a_suspend_that_frees_nothing_keeps_the_shared_page() {
    let (model, stores, _ctx) = device(95, 16);
    let tracker = Arc::new(crate::store::vm::VmTracker::new(16));
    stores.kv.lock().attach_vm_tracker(tracker);
    let parent = set(model, &stores, 1, 1);
    let mut kv = stores.kv.lock();
    let page = kv.lookup(parent.id, 0).unwrap();
    let fork = kv.fork(parent.id).unwrap();
    for ws in [parent.id, fork] {
        assert_eq!(kv.vm_suspend(&[ws].into()), 0);
        assert!(kv.credit_ref(page).is_some());
    }
}

/// A page put out counts once against the room below the device, whichever
/// sets list it and however often each is asked again.
#[test]
fn a_page_put_out_counts_once() {
    let (model, stores, _ctx) = device(96, 16);
    let tracker = Arc::new(crate::store::vm::VmTracker::new(16));
    stores.kv.lock().attach_vm_tracker(tracker);
    let parent = set(model, &stores, 1, 1);
    let mut kv = stores.kv.lock();
    let fork = kv.fork(parent.id).unwrap();
    assert_eq!(kv.vm_suspend(&[parent.id, fork].into()), 1);
    for ws in [parent.id, fork, parent.id, fork] {
        assert_eq!(kv.vm_suspend(&[ws].into()), 0);
        assert_eq!(kv.vm_suspended_total(), 1);
    }
}
