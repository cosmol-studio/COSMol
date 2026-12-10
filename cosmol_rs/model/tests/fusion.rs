use burn::tensor::{Device, FloatDType, Int, Tensor, TensorData};
use cosmol_dock_model::{fused, kernels, network::download};
fn t<const D: usize>(n: [usize; D], p: usize, d: &Device) -> Tensor<D> {
    let len = n.iter().product();
    Tensor::<D>::from_data(
        TensorData::new(
            (0..len)
                .map(|i| (((i * 17 + p) % 31) as f32 - 15.) / 128.)
                .collect::<Vec<_>>(),
            n,
        ),
        d,
    )
    .cast(FloatDType::F16)
}
fn ints(v: Vec<i32>, d: &Device) -> Tensor<1, Int> {
    Tensor::from_data(TensorData::new(v.clone(), [v.len()]), d)
}
fn linear(x: Tensor<2>, w: Tensor<2>, b: Tensor<1>) -> Tensor<2> {
    x.matmul(w) + b.unsqueeze()
}
fn compare(a: Tensor<2>, b: Tensor<2>) {
    let a = download(a);
    let b = download(b);
    assert_eq!(a.len(), b.len());
    let max = a
        .iter()
        .zip(&b)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f32::max);
    let rms = (a.iter().zip(&b).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / a.len() as f32).sqrt();
    eprintln!("fused/reference max={max:.8e} rms={rms:.8e}");
    assert!(a.iter().all(|v| v.is_finite()) && max < 0.002);
}
#[test]
#[ignore = "requires GPU 1"]
fn tensor_core_blocks_preserve_formulas() {
    cosmol_dock_model::initialize();
    let d = Device::cuda(1);
    if let Ok(k) = std::env::var("COSMOL_MMA_K") {
        assert_eq!(
            fused::native::device_k(&d),
            k.parse::<usize>().unwrap(),
            "requested MMA path was not exercised"
        );
    }
    for n in [1, 9, 10, 11, 32] {
        let x = t([n, 128], 1, &d);
        let v = t([n, 3, 128], 2, &d);
        let mw = t([256, 128], 3, &d).transpose();
        let w1 = t([256, 256], 4, &d).transpose();
        let b1 = t([256], 5, &d);
        let w2 = t([256, 256], 6, &d).transpose();
        let b2 = t([256], 7, &d);
        let cw = t([128, 128], 8, &d).transpose();
        let mix = v
            .clone()
            .reshape([n * 3, 128])
            .matmul(mw.clone())
            .reshape([n, 3, 256]);
        let context = Tensor::cat(vec![x.clone(), kernels::norm_packed(mix.clone())], 1);
        let h = burn::tensor::activation::silu(linear(context, w1.clone(), b1.clone()));
        let comb = linear(h, w2.clone(), b2.clone());
        let cross = kernels::cross_packed(mix.clone())
            .reshape([n * 3, 128])
            .matmul(cw.clone())
            .reshape([n, 3, 128]);
        let (a, b) = kernels::update_packed(x.clone(), v.clone(), mix, comb, cross);
        let (aa, bb) = fused::update(x, v, mw, w1, b1, w2, b2, cw);
        compare(a, aa);
        compare(b.reshape([n * 3, 128]), bb.reshape([n * 3, 128]));
    }
    for n in [1, 15, 16, 17] {
        let x = t([n, 128], 1, &d);
        let v = t([n, 3, 128], 2, &d);
        let w = t([256, 128], 3, &d).transpose();
        let b = t([256], 4, &d);
        let wv = t([256, 128], 5, &d).transpose();
        let q = linear(x.clone(), w.clone(), b.clone());
        let qv = v.clone().reshape([n * 3, 128]).matmul(wv.clone());
        let (qq, qqv) = fused::qkv(x, v, w, b, wv);
        compare(q, qq);
        compare(qv, qqv.reshape([n * 3, 256]));
    }

    for n in [1, 9, 10, 11, 32] {
        let e = n * 2;
        let x = t([n, 128], 1, &d);
        let v = t([n, 3, 128], 2, &d);
        let q = t([n, 256], 3, &d);
        let qv = t([n, 3, 256], 4, &d);
        let ev = t([e, 256], 5, &d);
        let fd = t([e, 384], 6, &d);
        let unit = t([e, 3], 7, &d);
        let cut = t([e], 8, &d);
        let src = ints((0..e).map(|i| ((i * 3 + 1) % n) as i32).collect(), &d);
        let ptr = ints((0..=n).map(|i| (i * 2) as i32).collect(), &d);
        let dw = t([128], 9, &d);
        let db = t([128], 10, &d);
        let dvw = t([128], 11, &d);
        let mw = t([256, 128], 12, &d).transpose();
        let w1 = t([256, 256], 13, &d).transpose();
        let b1 = t([256], 14, &d);
        let w2 = t([256, 256], 15, &d).transpose();
        let b2 = t([256], 16, &d);
        let cw = t([128, 128], 17, &d).transpose();
        let (a, b) = kernels::aggregate_dyt(
            x.clone(),
            v.clone(),
            q.clone(),
            qv.clone(),
            ev.clone(),
            fd.clone(),
            fd.clone(),
            unit.clone(),
            cut.clone(),
            src.clone(),
            ptr.clone(),
            dw.clone(),
            db.clone(),
            dvw.clone(),
            0.5,
            0.6,
            true,
        );
        let (a, b) = fused::update(
            a,
            b,
            mw.clone(),
            w1.clone(),
            b1.clone(),
            w2.clone(),
            b2.clone(),
            cw.clone(),
        );
        let (aa, bb) = fused::aggregate_update(
            x, v, q, qv, ev, fd, unit, cut, src, ptr, dw, db, dvw, 0.5, 0.6, mw, w1, b1, w2, b2, cw,
        );
        let va = download(a);
        let vb = download(aa);
        assert_eq!(va, vb, "fused scalar aggregation mismatch");
        assert_eq!(
            download(b),
            download(bb),
            "fused vector aggregation mismatch"
        );
    }
    for e in [1, 15, 16, 17, 37] {
        let n = 13;
        let q = t([n, 256], 1, &d);
        let qv = t([n, 3, 256], 2, &d);
        let edge = t([e, 128], 3, &d);
        let unit = t([e, 3], 4, &d);
        let src = ints((0..e).map(|i| (i % n) as i32).collect(), &d);
        let dst = ints((0..e).map(|i| ((i * 3 + 1) % n) as i32).collect(), &d);
        let pw = t([256, 128], 5, &d).transpose();
        let pb = t([256], 6, &d);
        let ew = t([128, 128], 7, &d).transpose();
        let eb = t([128], 8, &d);
        let fw = t([384, 128], 9, &d).transpose();
        let fb = t([384], 10, &d);
        let p = linear(edge.clone(), pw.clone(), pb.clone());
        let att = kernels::attention_packed(
            q.clone(),
            qv.clone(),
            p.clone(),
            unit.clone(),
            src.clone(),
            dst.clone(),
        );
        let h = burn::tensor::activation::silu(linear(att, ew.clone(), eb.clone()));
        let f = linear(h, fw.clone(), fb.clone());
        let (pp, ff) = fused::edge(q, qv, edge, unit, src, dst, pw, pb, ew, eb, fw, fb);
        compare(p, pp);
        compare(f, ff);
    }
    {
        let sizes = [1usize, 15, 16, 17, 35];
        let l: usize = sizes.iter().sum();
        let groups = sizes.len();
        let n = l * 2 + 1;
        let x = t([n, 128], 1, &d);
        let v = t([n, 3, 128], 2, &d);
        let lig = ints((0..l).map(|i| (i * 2 + 1) as i32).collect(), &d);
        let mut ps = vec![0i32];
        for size in sizes {
            ps.push(ps.last().unwrap() + size as i32);
        }
        let ptr = ints(ps, &d);
        let rw = t([1, 128], 3, &d).transpose();
        let rb = t([1], 4, &d);
        let w0 = t([256, 128], 5, &d).transpose();
        let b0 = t([256], 6, &d);
        let w1 = t([256, 256], 7, &d).transpose();
        let b1 = t([256], 8, &d);
        let w2 = t([1, 256], 9, &d).transpose();
        let b2 = t([1], 10, &d);
        let aw0 = t([128, 128], 11, &d).transpose();
        let ab0 = t([128], 12, &d);
        let aw = t([1, 128], 13, &d).transpose();
        let ab = t([1], 14, &d);
        let tw = t([1, 128], 15, &d).transpose();
        let tb = t([1], 16, &d);
        let sw = t([128, 128], 17, &d).transpose();
        let sb = t([128], 18, &d);
        let a = x.clone().select(0, lig.clone());
        let b = v.clone().select(0, lig.clone());
        let raw = linear(b.clone().reshape([l * 3, 128]), rw.clone(), rb.clone()).reshape([l, 3]);
        let len = raw.clone().powf_scalar(2.0).sum_dim(1).sqrt() + 1e-5;
        let h = burn::tensor::activation::silu(linear(a.clone(), w0.clone(), b0.clone()));
        let h = burn::tensor::activation::silu(linear(h, w1.clone(), b1.clone()));
        let vel = raw / len * (linear(h, w2.clone(), b2.clone()) * 0.5).tanh();
        let mean =
            kernels::pool(b.clone().reshape([l, 384]), ptr.clone(), 0).reshape([groups * 3, 128]);
        let rot = kernels::pool(
            linear(b.reshape([l * 3, 128]), aw0.clone(), ab0.clone()).reshape([l, 384]),
            ptr.clone(),
            0,
        )
        .reshape([groups * 3, 128]);
        let axis = linear(rot, aw.clone(), ab.clone()).reshape([groups, 3]);
        let theta = linear(kernels::pool(a, ptr.clone(), 1), tw.clone(), tb.clone());
        let shift = linear(mean, sw.clone(), sb.clone())
            .reshape([groups, 3, 128])
            .mean_dim(2)
            .squeeze_dim(2);
        let (aa, bb, cc, dd) = fused::dock_head(
            x, v, lig, ptr, rw, rb, w0, b0, w1, b1, w2, b2, aw0, ab0, aw, ab, tw, tb, sw, sb, 0.5,
            1.0,
        );
        compare(vel, aa);
        compare(axis, bb);
        compare(theta, cc);
        compare(shift, dd);
    }

    for n in [1, 9, 10, 11, 32] {
        let mut sources = vec![];
        let mut dests = vec![];
        let mut offsets = vec![0i32];
        for row in 0..n {
            let degree = if n == 1 {
                3
            } else if row % 5 == 0 {
                0
            } else {
                (row * 7) % 51 + 1
            };
            for j in 0..degree {
                sources.push(((row * 3 + j) % n) as i32);
                dests.push(row as i32);
            }
            offsets.push(sources.len() as i32);
        }
        let e = sources.len();
        let src = ints(sources, &d);
        let dst = ints(dests, &d);
        let ptr = ints(offsets, &d);
        let x = t([n, 128], 1, &d);
        let v = t([n, 3, 128], 2, &d);
        let q = t([n, 256], 3, &d);
        let qv = t([n, 3, 256], 4, &d);
        let edge = t([e, 128], 5, &d);
        let u = t([e, 3], 6, &d);
        let cut = t([e], 7, &d);
        let pw = t([256, 128], 8, &d).transpose();
        let pb = t([256], 9, &d);
        let ew = t([128, 128], 10, &d).transpose();
        let eb = t([128], 11, &d);
        let fw = t([384, 128], 12, &d).transpose();
        let fb = t([384], 13, &d);
        let dw = t([128], 14, &d);
        let db = t([128], 15, &d);
        let dvw = t([128], 16, &d);
        let mw = t([256, 128], 17, &d).transpose();
        let w1 = t([256, 256], 18, &d).transpose();
        let b1 = t([256], 19, &d);
        let w2 = t([256, 256], 20, &d).transpose();
        let b2 = t([256], 21, &d);
        let cw = t([128, 128], 22, &d).transpose();
        let (pe, fd) = fused::edge(
            q.clone(),
            qv.clone(),
            edge.clone(),
            u.clone(),
            src.clone(),
            dst.clone(),
            pw.clone(),
            pb.clone(),
            ew.clone(),
            eb.clone(),
            fw.clone(),
            fb.clone(),
        );
        let (a, b) = kernels::aggregate_dyt(
            x.clone(),
            v.clone(),
            q.clone(),
            qv.clone(),
            pe,
            fd.clone(),
            fd,
            u.clone(),
            cut.clone(),
            src.clone(),
            ptr.clone(),
            dw.clone(),
            db.clone(),
            dvw.clone(),
            0.5,
            0.6,
            true,
        );
        let (a, b) = fused::update(
            a,
            b,
            mw.clone(),
            w1.clone(),
            b1.clone(),
            w2.clone(),
            b2.clone(),
            cw.clone(),
        );
        let qw = t([256, 128], 23, &d).transpose();
        let qb = t([256], 24, &d);
        let qvw = t([256, 128], 25, &d).transpose();
        let flatten = |w: Tensor<2>| {
            let size = w.dims().iter().product::<usize>();
            w.transpose().reshape([size])
        };
        let blob = Tensor::cat(
            vec![
                flatten(qw.clone()),
                qb.clone(),
                flatten(qvw.clone()),
                flatten(pw.clone()),
                pb.clone(),
                flatten(ew.clone()),
                eb.clone(),
                flatten(fw.clone()),
                fb.clone(),
                dw.clone(),
                db.clone(),
                dvw.clone(),
                flatten(mw.clone()),
                flatten(w1.clone()),
                b1.clone(),
                flatten(w2.clone()),
                b2.clone(),
                flatten(cw.clone()),
            ],
            0,
        );
        let blob = if fused::native::device_k(&d) > 0 {
            let mut values = download(blob);
            fused::native::pack_values(&mut values, fused::native::device_k(&d));
            Tensor::<1>::from_data(
                burn::tensor::TensorData::new(values, [fused::packed::LEN]),
                &d,
            )
            .cast(burn::tensor::FloatDType::F16)
        } else {
            blob
        };
        assert_eq!(blob.dims(), [fused::packed::LEN]);
        if fused::native::device_k(&d) > 0 {
            let (te, tf) = fused::tiled::edge(
                q.clone(),
                qv.clone(),
                edge.clone(),
                u.clone(),
                src.clone(),
                dst.clone(),
                blob.clone(),
            );
            let (re, rf) = fused::edge(
                q.clone(),
                qv.clone(),
                edge.clone(),
                u.clone(),
                src.clone(),
                dst.clone(),
                pw.clone(),
                pb.clone(),
                ew.clone(),
                eb.clone(),
                fw.clone(),
                fb.clone(),
            );
            assert_eq!(
                download(te.clone()),
                download(re.slice([0..e, 0..128])),
                "tiled edge projection mismatch"
            );
            assert_eq!(download(tf), download(rf), "tiled edge filters mismatch");
        }
        let (pq, pqv) = fused::packed::qkv(x.clone(), v.clone(), blob.clone());
        let (rq, rqv) = fused::qkv(x.clone(), v.clone(), qw, qb, qvw);
        assert_eq!(download(pq), download(rq));
        assert_eq!(download(pqv), download(rqv));
        let (aa, bb) = fused::message_update(
            x.clone(),
            v.clone(),
            q.clone(),
            qv.clone(),
            edge.clone(),
            u.clone(),
            cut.clone(),
            pw.clone(),
            pb.clone(),
            ew.clone(),
            eb.clone(),
            fw.clone(),
            fb.clone(),
            dw.clone(),
            db.clone(),
            dvw.clone(),
            mw.clone(),
            w1.clone(),
            b1.clone(),
            w2.clone(),
            b2.clone(),
            cw.clone(),
            src.clone(),
            dst.clone(),
            ptr.clone(),
            0.5,
            0.6,
        );
        let (pa, pb) = fused::packed::message(
            x.clone(),
            v.clone(),
            q.clone(),
            qv.clone(),
            edge.clone(),
            u.clone(),
            cut.clone(),
            src.clone(),
            dst.clone(),
            ptr.clone(),
            blob.clone(),
            0.5,
            0.6,
        );
        let (wa, wb) = fused::wide::message(
            x.clone(),
            v.clone(),
            q.clone(),
            qv.clone(),
            edge.clone(),
            u.clone(),
            cut.clone(),
            src.clone(),
            dst.clone(),
            ptr.clone(),
            blob.clone(),
            0.5,
            0.6,
        );
        assert_eq!(download(wa), download(aa.clone()), "wide scalar mismatch");
        assert_eq!(download(wb), download(bb.clone()), "wide vector mismatch");
        let (ca, cb) =
            fused::packed::aggregate(x, v, q, qv, edge, u, cut, src, dst, ptr, blob, 0.5, 0.6);
        let (ca, cb) = fused::update(ca, cb, mw, w1, b1, w2, b2, cw);
        assert_eq!(
            download(ca),
            download(aa.clone()),
            "split aggregate scalar mismatch"
        );
        assert_eq!(
            download(cb),
            download(bb.clone()),
            "split aggregate vector mismatch"
        );
        assert_eq!(download(pa), download(aa.clone()), "packed scalar mismatch");
        assert_eq!(download(pb), download(bb.clone()), "packed vector mismatch");
        assert_eq!(download(a), download(aa), "shared message scalar mismatch");
        assert_eq!(download(b), download(bb), "shared message vector mismatch");
    }
    for kind in 0..4u32 {
        let (n, e) = (17, 33);
        let elements = ints((0..n).map(|i| (i % 31) as i32).collect(), &d);
        let chir = ints((0..n).map(|i| (i % 4) as i32).collect(), &d);
        let mask = ints((0..n).map(|i| (i % 2) as i32).collect(), &d);
        let types = ints((0..e).map(|i| (i % 5) as i32).collect(), &d);
        let ec = ints((0..e).map(|i| (i % 2) as i32).collect(), &d);
        let vec = t([e, 3], 1, &d);
        let aw = t([31, 128], 2, &d);
        let bw = t([4, 128], 3, &d);
        let cw = t([2, 128], 4, &d);
        let te = t([1, 128], 5, &d);
        let task = t([1, 128], 6, &d);
        let ew = t([5, 128], 7, &d);
        let ecw = t([2, 128], 8, &d);
        let offset = t([128], 9, &d);
        let rw = t([128, 128], 10, &d).transpose();
        let rb = t([128], 11, &d);
        let mut x = aw.clone().select(0, elements.clone());
        if kind == 0 || kind == 2 {
            x = x + bw.clone().select(0, chir.clone());
        }
        if kind == 2 {
            x = x + cw.clone().select(0, mask.clone()) + te.clone() + task.clone();
        }
        if kind == 3 {
            x = x + bw.clone().select(0, mask.clone());
        }
        let len = vec.clone().powf_scalar(2.0).sum_dim(1).sqrt() + 1e-3;
        let unit = vec.clone() / len.clone();
        let cut = ((len.clone() / 8.0 * 16.0 - 14.0).tanh() * (-0.5) + 0.5).reshape([e, 1]);
        let gauss = ((len - offset.clone().unsqueeze()).powf_scalar(2.0) * (-0.5)).exp();
        let mut edge = ew.clone().select(0, types.clone());
        if kind == 2 {
            edge = edge + ecw.clone().select(0, ec.clone());
        }
        let edge = edge + linear(gauss, rw.clone(), rb.clone());
        let (xx, vv, ee, uu, cc) = fused::initialize(
            elements, chir, mask, types, ec, vec, aw, bw, cw, te, task, ew, ecw, offset, rw, rb,
            -0.5, 8.0, kind,
        );
        compare(x, xx);
        assert!(download(vv).iter().all(|v| *v == 0.0));
        compare(edge, ee);
        compare(unit, uu);
        compare(cut, cc.reshape([e, 1]));
    }
}
