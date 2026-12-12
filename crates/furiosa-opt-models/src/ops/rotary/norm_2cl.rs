//! Two-cluster 64-row double-buffered HeadNorm + Rotary (`live > 32`), utilizing all 512 slices
//! with compile-time `EPS` and 16-wide BF16 fetch while keeping VRF <= 4 KiB/slice.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{Half, OutputHalf, Rotation, Row};

axes![
    TileRows64 = 64,
    HalfTile32 = 32,
    TileRows512 = 512,
    HalfTile256 = 256,
    SubTile4 = 4
];

#[derive(Clone, Debug)]
struct Tile512Rps<W, H>(PhantomData<(W, H)>);

impl<W: AxisName, H: AxisName> AxisName for Tile512Rps<W, H> {
    const NAME: Ident = Ident::new("Norm512Rps");
    const SIZE: usize = HalfTile256::SIZE / (256 / (W::SIZE / H::SIZE));
}

#[derive(Clone, Debug)]
struct Tile512Sub<W, H>(PhantomData<(W, H)>);

impl<W: AxisName, H: AxisName> AxisName for Tile512Sub<W, H> {
    const NAME: Ident = Ident::new("Norm512Sub");
    const SIZE: usize = Tile512Rps::<W, H>::SIZE / SubTile4::SIZE;
}

#[derive(Clone, Debug)]
struct TileRps<W, H>(PhantomData<(W, H)>);

impl<W: AxisName, H: AxisName> AxisName for TileRps<W, H> {
    const NAME: Ident = Ident::new("Norm2ClRps");
    const SIZE: usize = {
        let heads = W::SIZE / H::SIZE;
        let row_slices = 256 / heads;
        HalfTile32::SIZE / row_slices
    };
}

#[derive(Clone, Debug)]
struct Units2Cl<Total, W, const COUNT: usize>(PhantomData<(Total, W)>);

impl<Total: AxisName, W: AxisName, const COUNT: usize> AxisName for Units2Cl<Total, W, COUNT> {
    const NAME: Ident = Ident::new("Norm2ClUnits");
    const SIZE: usize = Total::SIZE / (W::SIZE / COUNT);
}

#[derive(Clone, Debug)]
struct UnitHeads2Cl<W, H, const COUNT: usize>(PhantomData<(W, H)>);

impl<W: AxisName, H: AxisName, const COUNT: usize> AxisName for UnitHeads2Cl<W, H, COUNT> {
    const NAME: Ident = Ident::new("Norm2ClUnitHeads");
    const SIZE: usize = (W::SIZE / COUNT) / H::SIZE;
}

#[derive(Clone, Debug)]
struct Count2Cl<const COUNT: usize>;

impl<const COUNT: usize> AxisName for Count2Cl<COUNT> {
    const NAME: Ident = Ident::new("Norm2ClCount");
    const SIZE: usize = COUNT;
}

type Cl2 = m![TileRows64 / HalfTile32];
type Sl2<W, H, const COUNT: usize> = m![
    { Symbol<Count2Cl<COUNT>> },
    { Symbol<UnitHeads2Cl<W, H, COUNT>> },
    TileRows64 % HalfTile32 / ({ Symbol<TileRps<W, H>> })
];
type Dm2<D, W, H, Chips, const COUNT: usize, E> = DmTensor<D, Chips, Cl2, Sl2<W, H, COUNT>, E>;
type Vrf2<W, H, Chips, const COUNT: usize, E> = VrfTensor<f32, Chips, Cl2, Sl2<W, H, COUNT>, E>;
type Lanes2<W, H> = crate::ops::normalization::Lanes<
    m![TileRows64 % ({ Symbol<TileRps<W, H>> }), H / 8],
    m![H % 8],
    m![TileRows64 % ({ Symbol<TileRps<W, H>> }), H / 8, H % 8 / 4 % 2],
    m![H % 4],
    m![TileRows64 % ({ Symbol<TileRps<W, H>> }), H / 16],
    m![H % 16],
    m![H % 8],
>;

type Cl512 = m![TileRows512 / HalfTile256];
type Sl512<W, H, const COUNT: usize> = m![
    { Symbol<Count2Cl<COUNT>> },
    { Symbol<UnitHeads2Cl<W, H, COUNT>> },
    TileRows512 % HalfTile256 / ({ Symbol<Tile512Rps<W, H>> })
];
type Dm512<D, W, H, Chips, const COUNT: usize, E> =
    DmTensor<D, Chips, Cl512, Sl512<W, H, COUNT>, E>;
type Vrf512<W, H, Chips, const COUNT: usize, E> =
    VrfTensor<f32, Chips, Cl512, Sl512<W, H, COUNT>, E>;
type Lanes512<W, H> = crate::ops::normalization::Lanes<
    m![TileRows512 % ({ Symbol<Tile512Rps<W, H>> }), H / 8],
    m![H % 8],
    m![TileRows512 % ({ Symbol<Tile512Rps<W, H>> }), H / 8, H % 8 / 4 % 2],
    m![H % 4],
    m![TileRows512 % ({ Symbol<Tile512Rps<W, H>> }), H / 16],
    m![H % 16],
    m![H % 8],
>;

#[allow(clippy::too_many_arguments)]
fn run_2cl_512<
    R: AxisName,
    Total: AxisName,
    Width: AxisName,
    Head: AxisName,
    Chips: M,
    const EPS: usize,
    const OFFSET: usize,
    const COUNT: usize,
>(
    device: &mut Device,
    weight_hbm: &HbmTensor<f32, Chips, m![Head]>,
    input: &HbmTensor<bf16, Chips, m![R, Total]>,
    rotation: &Rotation<Head, Chips, R>,
    output: &mut HbmTensor<bf16, Chips, m![R, Width]>,
) {
    type Rps<W, H> = Symbol<Tile512Rps<W, H>>;
    type Sub<W, H> = Symbol<Tile512Sub<W, H>>;
    type U<T, W, const C: usize> = Symbol<Units2Cl<T, W, C>>;
    type Uh<W, H, const C: usize> = Symbol<UnitHeads2Cl<W, H, C>>;
    type Cnt<const C: usize> = Symbol<Count2Cl<C>>;

    let unit_width = Width::SIZE / COUNT;
    let unit_offset = OFFSET / unit_width;
    let total_tiles = R::SIZE / TileRows512::SIZE;

    let w_dm: Dm512<f32, Width, Head, Chips, COUNT, m![Head]> = weight_hbm.to_dm(&mut device.tdma);
    let weight: Vrf512<Width, Head, Chips, COUNT, m![Head]> = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![Head / 8], m![Head % 8]>()
        .collect::<m![Head / 8], m![Head % 8]>()
        .to_vrf();
    drop(w_dm);

    let banded_in = unsafe {
        input.view().reshape::<Chips, m![
            R / TileRows512,
            TileRows512,
            { U<Total, Width, COUNT> },
            { Uh<Width, Head, COUNT> },
            Head
        ]>()
    };
    let low_all = unsafe {
        rotation
            .low
            .view()
            .reshape::<Chips, m![R / TileRows512, TileRows512, OutputHalf, { Symbol<Row<Head>> }]>()
    };
    let high_all = unsafe {
        rotation
            .high
            .view()
            .reshape::<Chips, m![R / TileRows512, TileRows512, OutputHalf, { Symbol<Row<Head>> }]>()
    };

    let load_tile = |device: &mut Device,
                     t: usize,
                     raw: &mut Dm512<
        bf16,
        Width,
        Head,
        Chips,
        COUNT,
        m![TileRows512 % ({ Rps<Width, Head> }), Head],
    >,
                     low_dm: &mut Dm512<
        bf16,
        Width,
        Head,
        Chips,
        COUNT,
        m![TileRows512 % ({ Rps<Width, Head> }), OutputHalf, { Symbol<Row<Head>> }],
    >,
                     high_dm: &mut Dm512<
        bf16,
        Width,
        Head,
        Chips,
        COUNT,
        m![TileRows512 % ({ Rps<Width, Head> }), OutputHalf, { Symbol<Row<Head>> }],
    >| {
        let tile_in = banded_in.tile::<m![R / TileRows512], 1, m![
            R / TileRows512 = 1 # (R / TileRows512),
            TileRows512,
            { U<Total, Width, COUNT> },
            { Uh<Width, Head, COUNT> },
            Head
        ]>(t);
        #[unroll]
        for u in 0..COUNT {
            tile_in
                .tile::<m![{ U<Total, Width, COUNT> }], 1, m![
                    R / TileRows512 = 1 # (R / TileRows512),
                    TileRows512,
                    { U<Total, Width, COUNT> } = 1 # ({ U<Total, Width, COUNT> }),
                    { Uh<Width, Head, COUNT> },
                    Head
                ]>(unit_offset + u)
                .to_dm_view(
                    &mut device.tdma,
                    raw.view_mut().slice_tile::<m![{ Cnt<COUNT> }], 1, m![
                        { Cnt<COUNT> } = 1 #{!} ({ Cnt<COUNT> }),
                        { Uh<Width, Head, COUNT> },
                        TileRows512 % HalfTile256 / ({ Rps<Width, Head> })
                    ]>(u),
                );
        }
        low_all
            .tile::<m![R / TileRows512], 1, m![
                R / TileRows512 = 1 # (R / TileRows512),
                TileRows512,
                OutputHalf,
                { Symbol<Row<Head>> }
            ]>(t)
            .to_dm_view(&mut device.tdma, low_dm.view_mut());
        high_all
            .tile::<m![R / TileRows512], 1, m![
                R / TileRows512 = 1 # (R / TileRows512),
                TileRows512,
                OutputHalf,
                { Symbol<Row<Head>> }
            ]>(t)
            .to_dm_view(&mut device.tdma, high_dm.view_mut());
    };

    let compute_tile = |device: &mut Device,
                        raw: &Dm512<
        bf16,
        Width,
        Head,
        Chips,
        COUNT,
        m![TileRows512 % ({ Rps<Width, Head> }), Head],
    >,
                        low_dm: &Dm512<
        bf16,
        Width,
        Head,
        Chips,
        COUNT,
        m![TileRows512 % ({ Rps<Width, Head> }), OutputHalf, { Symbol<Row<Head>> }],
    >,
                        high_dm: &Dm512<
        bf16,
        Width,
        Head,
        Chips,
        COUNT,
        m![TileRows512 % ({ Rps<Width, Head> }), OutputHalf, { Symbol<Row<Head>> }],
    >,
                        out_dm: &mut Dm512<
        bf16,
        Width,
        Head,
        Chips,
        COUNT,
        m![TileRows512 % ({ Rps<Width, Head> }), Head],
    >| {
        let mean: Dm512<
            f32,
            Width,
            Head,
            Chips,
            COUNT,
            m![TileRows512 % ({ Rps<Width, Head> }), 1 # 8],
        > = crate::ops::normalization::Squares::<
            Lanes512<Width, Head>,
            Head,
            m![TileRows512 % ({ Rps<Width, Head> })],
            m![1],
            EPS,
        >::of(&mut device.main, raw.view())
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
        let inverse: Vrf512<
            Width,
            Head,
            Chips,
            COUNT,
            m![TileRows512 % ({ Rps<Width, Head> }), 1 # 8],
        > = crate::ops::normalization::Root::<m![TileRows512 % ({ Rps<Width, Head> })], m![1 # 8]>::of(
            &mut device.sub,
            mean.view(),
            |sq| sq,
        )
        .to_vrf();
        drop(mean);

        let normed: Dm512<
            bf16,
            Width,
            Head,
            Chips,
            COUNT,
            m![TileRows512 % ({ Rps<Width, Head> }), Head],
        > = crate::ops::normalization::Scale::<Lanes512<Width, Head>>::of(
            &mut device.main,
            raw.view(),
            &inverse,
            &weight,
        )
        .commit();
        drop(inverse);

        let low_sub_all = unsafe {
            low_dm.view().reshape::<
                Chips,
                Cl512,
                Sl512<Width, Head, COUNT>,
                m![{ Sub<Width, Head> }, SubTile4, OutputHalf, { Symbol<Row<Head>> }],
            >()
        };
        let high_sub_all = unsafe {
            high_dm.view().reshape::<
                Chips,
                Cl512,
                Sl512<Width, Head, COUNT>,
                m![{ Sub<Width, Head> }, SubTile4, OutputHalf, { Symbol<Row<Head>> }],
            >()
        };
        let norm_sub_all = unsafe {
            normed.view().reshape::<
                Chips,
                Cl512,
                Sl512<Width, Head, COUNT>,
                m![{ Sub<Width, Head> }, SubTile4, Half, { Symbol<Row<Head>> }],
            >()
        };
        #[unroll]
        for sg in 0..Tile512Sub::<Width, Head>::SIZE {
            let low: Vrf512<
                Width,
                Head,
                Chips,
                COUNT,
                m![SubTile4, OutputHalf, { Symbol<Row<Head>> }],
            > = device
                .sub
                .begin(low_sub_all.clone().tile::<m![{ Sub<Width, Head> }], 1, m![
                    { Sub<Width, Head> } = 1 # ({ Sub<Width, Head> }),
                    SubTile4,
                    OutputHalf,
                    { Symbol<Row<Head>> }
                ]>(sg))
                .fetch::<m![SubTile4, OutputHalf, { Symbol<Row<Head>> } / 16], m![
                    { Symbol<Row<Head>> } % 16
                ]>()
                .fetch_cast::<f32>()
                .collect::<m![SubTile4, OutputHalf, { Symbol<Row<Head>> } / 8], m![
                    { Symbol<Row<Head>> } % 8
                ]>()
                .to_vrf();
            let high: Vrf512<
                Width,
                Head,
                Chips,
                COUNT,
                m![SubTile4, OutputHalf, { Symbol<Row<Head>> }],
            > = device
                .sub
                .begin(high_sub_all.clone().tile::<m![{ Sub<Width, Head> }], 1, m![
                    { Sub<Width, Head> } = 1 # ({ Sub<Width, Head> }),
                    SubTile4,
                    OutputHalf,
                    { Symbol<Row<Head>> }
                ]>(sg))
                .fetch::<m![SubTile4, OutputHalf, { Symbol<Row<Head>> } / 16], m![
                    { Symbol<Row<Head>> } % 16
                ]>()
                .fetch_cast::<f32>()
                .collect::<m![SubTile4, OutputHalf, { Symbol<Row<Head>> } / 8], m![
                    { Symbol<Row<Head>> } % 8
                ]>()
                .to_vrf();
            let halves = norm_sub_all.clone().tile::<m![{ Sub<Width, Head> }], 1, m![
                { Sub<Width, Head> } = 1 # ({ Sub<Width, Head> }),
                SubTile4,
                Half,
                { Symbol<Row<Head>> }
            ]>(sg);
            let rotated = unsafe {
                out_dm.view_mut().reshape::<
                    Chips,
                    Cl512,
                    Sl512<Width, Head, COUNT>,
                    m![{ Sub<Width, Head> }, SubTile4, OutputHalf, { Symbol<Row<Head>> }],
                >()
            }
            .tile::<m![{ Sub<Width, Head> }], 1, m![
                { Sub<Width, Head> } = 1 #{!} ({ Sub<Width, Head> }),
                SubTile4,
                OutputHalf,
                { Symbol<Row<Head>> }
            ]>(sg);
            device
                .main
                .begin_interleaved::<OutputHalf, _, _, _, _, _>(halves.clone(), halves)
                .fetch::<m![SubTile4, OutputHalf, Half, { Symbol<Row<Head>> } / 16], m![
                    { Symbol<Row<Head>> } % 16
                ]>()
                .fetch_cast::<f32>()
                .collect::<m![SubTile4, OutputHalf, Half, { Symbol<Row<Head>> } / 8], m![
                    { Symbol<Row<Head>> } % 8
                ]>()
                .vector_init()
                .vector_intra_slice_unzip::<
                    Half,
                    m![SubTile4, OutputHalf, { Symbol<Row<Head>> } / 8],
                >()
                .vector_narrow_split::<
                    m![SubTile4, OutputHalf, { Symbol<Row<Head>> } / 4],
                    m![{ Symbol<Row<Head>> } % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &low, ())
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), (), &high)
                .vector_fp_zip(FpBinaryOp::AddF)
                .vector_widen_concat::<
                    m![SubTile4, OutputHalf, { Symbol<Row<Head>> } / 8],
                    m![{ Symbol<Row<Head>> } % 8],
                >()
                .vector_final()
                .cast::<bf16, m![{ Symbol<Row<Head>> } % 8 # 16]>()
                .commit_trim::<m![{ Symbol<Row<Head>> } % 8]>()
                .commit_view(rotated);
        }
    };

    let mut store_tile = |device: &mut Device,
                          out_dm: &Dm512<
        bf16,
        Width,
        Head,
        Chips,
        COUNT,
        m![TileRows512 % ({ Rps<Width, Head> }), Head],
    >,
                          t: usize| {
        let dst = unsafe {
            output.view_mut().reshape::<Chips, m![
                R / TileRows512,
                TileRows512,
                { Cnt<COUNT> },
                { Uh<Width, Head, COUNT> },
                Head
            ]>()
        }
        .tile::<m![R / TileRows512], 1, m![
            R / TileRows512 = 1 #{!} (R / TileRows512),
            TileRows512,
            { Cnt<COUNT> },
            { Uh<Width, Head, COUNT> },
            Head
        ]>(t);
        out_dm.view().to_hbm_view(&mut device.tdma, dst);
    };

    let (mut raw_a, mut raw_b) = (DmTensor::new(), DmTensor::new());
    let (mut low_a, mut low_b) = (DmTensor::new(), DmTensor::new());
    let (mut high_a, mut high_b) = (DmTensor::new(), DmTensor::new());
    let (mut out_a, mut out_b) = (DmTensor::new(), DmTensor::new());
    load_tile(device, 0, &mut raw_a, &mut low_a, &mut high_a);
    load_tile(device, 1, &mut raw_b, &mut low_b, &mut high_b);
    #[unroll]
    for pair in 0..total_tiles / 2 {
        let at = 2 * pair;
        compute_tile(device, &raw_a, &low_a, &high_a, &mut out_a);
        if at + 2 < total_tiles {
            load_tile(device, at + 2, &mut raw_a, &mut low_a, &mut high_a);
        }
        store_tile(device, &out_a, at);
        compute_tile(device, &raw_b, &low_b, &high_b, &mut out_b);
        if at + 3 < total_tiles {
            load_tile(device, at + 3, &mut raw_b, &mut low_b, &mut high_b);
        }
        store_tile(device, &out_b, at + 1);
    }
}

pub(super) const fn supported<
    R: AxisName,
    Total: AxisName,
    Width: AxisName,
    Head: AxisName,
    const OFFSET: usize,
    const COUNT: usize,
>() -> bool {
    let heads = Width::SIZE / Head::SIZE;
    Head::SIZE.is_multiple_of(16)
        && (Head::SIZE / 2).is_multiple_of(16)
        && R::SIZE.is_multiple_of(TileRows64::SIZE)
        && heads > 0
        && heads.is_power_of_two()
        && heads <= 64
        && (256 / heads) <= HalfTile32::SIZE
        && HalfTile32::SIZE.is_multiple_of(256 / heads)
        && (HalfTile32::SIZE / (256 / heads)) <= 4
        && Width::SIZE.is_multiple_of(COUNT * Head::SIZE)
        && Total::SIZE.is_multiple_of(Width::SIZE / COUNT)
        && OFFSET.is_multiple_of(Width::SIZE / COUNT)
        && OFFSET + Width::SIZE <= Total::SIZE
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_2cl<
    R: AxisName,
    Total: AxisName,
    Width: AxisName,
    Head: AxisName,
    Chips: M,
    const EPS: usize,
    const OFFSET: usize,
    const COUNT: usize,
>(
    device: &mut Device,
    weight_hbm: &HbmTensor<f32, Chips, m![Head]>,
    input: &HbmTensor<bf16, Chips, m![R, Total]>,
    rotation: &Rotation<Head, Chips, R>,
    live: usize,
    output: &mut HbmTensor<bf16, Chips, m![R, Width]>,
) {
    type Rps<W, H> = Symbol<TileRps<W, H>>;
    type U<T, W, const C: usize> = Symbol<Units2Cl<T, W, C>>;
    type Uh<W, H, const C: usize> = Symbol<UnitHeads2Cl<W, H, C>>;
    type Cnt<const C: usize> = Symbol<Count2Cl<C>>;

    let unit_width = Width::SIZE / COUNT;
    let unit_offset = OFFSET / unit_width;
    let live_tiles = (live + TileRows64::SIZE - 1) / TileRows64::SIZE;
    if const {
        R::SIZE.is_multiple_of(TileRows512::SIZE)
            && (R::SIZE / TileRows512::SIZE).is_multiple_of(2)
            && Tile512Rps::<Width, Head>::SIZE.is_multiple_of(SubTile4::SIZE)
            && Tile512Sub::<Width, Head>::SIZE > 0
    } && live == R::SIZE
    {
        run_2cl_512::<R, Total, Width, Head, Chips, EPS, OFFSET, COUNT>(
            device, weight_hbm, input, rotation, output,
        );
        return;
    }

    let w_dm: Dm2<f32, Width, Head, Chips, COUNT, m![Head]> = weight_hbm.to_dm(&mut device.tdma);
    let weight: Vrf2<Width, Head, Chips, COUNT, m![Head]> = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![Head / 8], m![Head % 8]>()
        .collect::<m![Head / 8], m![Head % 8]>()
        .to_vrf();
    drop(w_dm);

    // SAFETY: `R` divides cleanly into `R / 64` tiles of `TileRows64`, and `Total` into `Units` of `Uh` heads.
    let banded_in = unsafe {
        input.view().reshape::<Chips, m![
            R / TileRows64,
            TileRows64,
            { U<Total, Width, COUNT> },
            { Uh<Width, Head, COUNT> },
            Head
        ]>()
    };
    // SAFETY: rotation rows divide cleanly into `R / 64` tiles of `TileRows64` x `(OutputHalf, Row)`.
    let low_all = unsafe {
        rotation
            .low
            .view()
            .reshape::<Chips, m![R / TileRows64, TileRows64, OutputHalf, { Symbol<Row<Head>> }]>()
    };
    let high_all = unsafe {
        rotation
            .high
            .view()
            .reshape::<Chips, m![R / TileRows64, TileRows64, OutputHalf, { Symbol<Row<Head>> }]>()
    };

    let load_tile = |device: &mut Device,
                     t: usize,
                     raw: &mut Dm2<
        bf16,
        Width,
        Head,
        Chips,
        COUNT,
        m![TileRows64 % ({ Rps<Width, Head> }), Head],
    >,
                     low_dm: &mut Dm2<
        bf16,
        Width,
        Head,
        Chips,
        COUNT,
        m![TileRows64 % ({ Rps<Width, Head> }), OutputHalf, { Symbol<Row<Head>> }],
    >,
                     high_dm: &mut Dm2<
        bf16,
        Width,
        Head,
        Chips,
        COUNT,
        m![TileRows64 % ({ Rps<Width, Head> }), OutputHalf, { Symbol<Row<Head>> }],
    >| {
        let tile_in = banded_in.tile::<m![R / TileRows64], 1, m![
            R / TileRows64 = 1 # (R / TileRows64),
            TileRows64,
            { U<Total, Width, COUNT> },
            { Uh<Width, Head, COUNT> },
            Head
        ]>(t);
        #[unroll]
        for u in 0..COUNT {
            tile_in
                .tile::<m![{ U<Total, Width, COUNT> }], 1, m![
                    R / TileRows64 = 1 # (R / TileRows64),
                    TileRows64,
                    { U<Total, Width, COUNT> } = 1 # ({ U<Total, Width, COUNT> }),
                    { Uh<Width, Head, COUNT> },
                    Head
                ]>(unit_offset + u)
                .to_dm_view(
                    &mut device.tdma,
                    raw.view_mut().slice_tile::<m![{ Cnt<COUNT> }], 1, m![
                        { Cnt<COUNT> } = 1 #{!} ({ Cnt<COUNT> }),
                        { Uh<Width, Head, COUNT> },
                        TileRows64 % HalfTile32 / ({ Rps<Width, Head> })
                    ]>(u),
                );
        }
        low_all
            .tile::<m![R / TileRows64], 1, m![
                R / TileRows64 = 1 # (R / TileRows64),
                TileRows64,
                OutputHalf,
                { Symbol<Row<Head>> }
            ]>(t)
            .to_dm_view(&mut device.tdma, low_dm.view_mut());
        high_all
            .tile::<m![R / TileRows64], 1, m![
                R / TileRows64 = 1 # (R / TileRows64),
                TileRows64,
                OutputHalf,
                { Symbol<Row<Head>> }
            ]>(t)
            .to_dm_view(&mut device.tdma, high_dm.view_mut());
    };

    let compute_tile = |device: &mut Device,
                        raw: &Dm2<
        bf16,
        Width,
        Head,
        Chips,
        COUNT,
        m![TileRows64 % ({ Rps<Width, Head> }), Head],
    >,
                        low_dm: &Dm2<
        bf16,
        Width,
        Head,
        Chips,
        COUNT,
        m![TileRows64 % ({ Rps<Width, Head> }), OutputHalf, { Symbol<Row<Head>> }],
    >,
                        high_dm: &Dm2<
        bf16,
        Width,
        Head,
        Chips,
        COUNT,
        m![TileRows64 % ({ Rps<Width, Head> }), OutputHalf, { Symbol<Row<Head>> }],
    >,
                        out_dm: &mut Dm2<
        bf16,
        Width,
        Head,
        Chips,
        COUNT,
        m![TileRows64 % ({ Rps<Width, Head> }), Head],
    >| {
        let mean: Dm2<
            f32,
            Width,
            Head,
            Chips,
            COUNT,
            m![TileRows64 % ({ Rps<Width, Head> }), 1 # 8],
        > = crate::ops::normalization::Squares::<
            Lanes2<Width, Head>,
            Head,
            m![TileRows64 % ({ Rps<Width, Head> })],
            m![1],
            EPS,
        >::of(&mut device.main, raw.view())
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
        let inverse: Vrf2<Width, Head, Chips, COUNT, m![TileRows64 % ({ Rps<Width, Head> }), 1 # 8]> =
            crate::ops::normalization::Root::<m![TileRows64 % ({ Rps<Width, Head> })], m![1 # 8]>::of(
                &mut device.sub,
                mean.view(),
                |sq| sq,
            )
            .to_vrf();
        drop(mean);

        let normed: Dm2<
            bf16,
            Width,
            Head,
            Chips,
            COUNT,
            m![TileRows64 % ({ Rps<Width, Head> }), Head],
        > = crate::ops::normalization::Scale::<Lanes2<Width, Head>>::of(
            &mut device.main,
            raw.view(),
            &inverse,
            &weight,
        )
        .commit();
        drop(inverse);

        let low: Vrf2<
            Width,
            Head,
            Chips,
            COUNT,
            m![TileRows64 % ({ Rps<Width, Head> }), OutputHalf, { Symbol<Row<Head>> }],
        > = device
            .sub
            .begin(low_dm.view())
            .fetch::<
                m![TileRows64 % ({ Rps<Width, Head> }), OutputHalf, { Symbol<Row<Head>> } / 16],
                m![{ Symbol<Row<Head>> } % 16],
            >()
            .fetch_cast::<f32>()
            .collect::<
                m![TileRows64 % ({ Rps<Width, Head> }), OutputHalf, { Symbol<Row<Head>> } / 8],
                m![{ Symbol<Row<Head>> } % 8],
            >()
            .to_vrf();
        let high: Vrf2<
            Width,
            Head,
            Chips,
            COUNT,
            m![TileRows64 % ({ Rps<Width, Head> }), OutputHalf, { Symbol<Row<Head>> }],
        > = device
            .sub
            .begin(high_dm.view())
            .fetch::<
                m![TileRows64 % ({ Rps<Width, Head> }), OutputHalf, { Symbol<Row<Head>> } / 16],
                m![{ Symbol<Row<Head>> } % 16],
            >()
            .fetch_cast::<f32>()
            .collect::<
                m![TileRows64 % ({ Rps<Width, Head> }), OutputHalf, { Symbol<Row<Head>> } / 8],
                m![{ Symbol<Row<Head>> } % 8],
            >()
            .to_vrf();

        // SAFETY: each head splits into two consecutive halves of `Row<Head>`.
        let halves = unsafe {
            normed.view().reshape::<
                Chips,
                Cl2,
                Sl2<Width, Head, COUNT>,
                m![TileRows64 % ({ Rps<Width, Head> }), Half, { Symbol<Row<Head>> }],
            >()
        };
        // SAFETY: the two rotated output halves form the head in order.
        let rotated = unsafe {
            out_dm.view_mut().reshape::<
                Chips,
                Cl2,
                Sl2<Width, Head, COUNT>,
                m![TileRows64 % ({ Rps<Width, Head> }), OutputHalf, { Symbol<Row<Head>> }],
            >()
        };
        device
            .main
            .begin_interleaved::<OutputHalf, _, _, _, _, _>(halves.clone(), halves)
            .fetch::<
                m![TileRows64 % ({ Rps<Width, Head> }), OutputHalf, Half, { Symbol<Row<Head>> } / 16],
                m![{ Symbol<Row<Head>> } % 16],
            >()
            .fetch_cast::<f32>()
            .collect::<
                m![TileRows64 % ({ Rps<Width, Head> }), OutputHalf, Half, { Symbol<Row<Head>> } / 8],
                m![{ Symbol<Row<Head>> } % 8],
            >()
            .vector_init()
            .vector_intra_slice_unzip::<
                Half,
                m![TileRows64 % ({ Rps<Width, Head> }), OutputHalf, { Symbol<Row<Head>> } / 8],
            >()
            .vector_narrow_split::<
                m![TileRows64 % ({ Rps<Width, Head> }), OutputHalf, { Symbol<Row<Head>> } / 4],
                m![{ Symbol<Row<Head>> } % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &low, ())
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), (), &high)
            .vector_fp_zip(FpBinaryOp::AddF)
            .vector_widen_concat::<
                m![TileRows64 % ({ Rps<Width, Head> }), OutputHalf, { Symbol<Row<Head>> } / 8],
                m![{ Symbol<Row<Head>> } % 8],
            >()
            .vector_final()
            .cast::<bf16, m![{ Symbol<Row<Head>> } % 8 # 16]>()
            .commit_trim::<m![{ Symbol<Row<Head>> } % 8]>()
            .commit_view(rotated);
    };

    let mut store_tile = |device: &mut Device,
                          out_dm: &Dm2<
        bf16,
        Width,
        Head,
        Chips,
        COUNT,
        m![TileRows64 % ({ Rps<Width, Head> }), Head],
    >,
                          t: usize| {
        // SAFETY: `R / 64` tiles write `TileRows64` rows x `(COUNT, UnitHeads, Head)` to `[R, Width]`.
        let dst = unsafe {
            output.view_mut().reshape::<Chips, m![
                R / TileRows64,
                TileRows64,
                { Cnt<COUNT> },
                { Uh<Width, Head, COUNT> },
                Head
            ]>()
        }
        .tile::<m![R / TileRows64], 1, m![
            R / TileRows64 = 1 #{!} (R / TileRows64),
            TileRows64,
            { Cnt<COUNT> },
            { Uh<Width, Head, COUNT> },
            Head
        ]>(t);
        out_dm.view().to_hbm_view(&mut device.tdma, dst);
    };

    let (mut raw_a, mut raw_b) = (DmTensor::new(), DmTensor::new());
    let (mut low_a, mut low_b) = (DmTensor::new(), DmTensor::new());
    let (mut high_a, mut high_b) = (DmTensor::new(), DmTensor::new());
    let (mut out_a, mut out_b) = (DmTensor::new(), DmTensor::new());
    let total_tiles = R::SIZE / TileRows64::SIZE;
    if live_tiles == 1 {
        load_tile(device, 0, &mut raw_a, &mut low_a, &mut high_a);
        compute_tile(device, &raw_a, &low_a, &high_a, &mut out_a);
        store_tile(device, &out_a, 0);
    } else if live_tiles == 2 {
        load_tile(device, 0, &mut raw_a, &mut low_a, &mut high_a);
        load_tile(device, 1, &mut raw_b, &mut low_b, &mut high_b);
        compute_tile(device, &raw_a, &low_a, &high_a, &mut out_a);
        store_tile(device, &out_a, 0);
        compute_tile(device, &raw_b, &low_b, &high_b, &mut out_b);
        store_tile(device, &out_b, 1);
    } else if live_tiles == total_tiles {
        load_tile(device, 0, &mut raw_a, &mut low_a, &mut high_a);
        load_tile(device, 1, &mut raw_b, &mut low_b, &mut high_b);
        #[unroll]
        for pair in 0..total_tiles / 2 {
            let at = 2 * pair;
            compute_tile(device, &raw_a, &low_a, &high_a, &mut out_a);
            if at + 2 < total_tiles {
                load_tile(device, at + 2, &mut raw_a, &mut low_a, &mut high_a);
            }
            store_tile(device, &out_a, at);
            compute_tile(device, &raw_b, &low_b, &high_b, &mut out_b);
            if at + 3 < total_tiles {
                load_tile(device, at + 3, &mut raw_b, &mut low_b, &mut high_b);
            }
            store_tile(device, &out_b, at + 1);
        }
    } else {
        for t in 0..live_tiles {
            load_tile(device, t, &mut raw_a, &mut low_a, &mut high_a);
            compute_tile(device, &raw_a, &low_a, &high_a, &mut out_a);
            store_tile(device, &out_a, t);
        }
    }
}
