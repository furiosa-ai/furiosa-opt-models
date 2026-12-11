//! Minimal two-concept schedule core re-exported from [`furiosa_opt_core`].

pub use furiosa_opt_core::{
    Context, MAPPING_LEVELS, MAX_CLUSTER, MAX_SLICES, MAX_SLICES_PER_CLUSTER, MAX_SRAM_PAGES,
    Mapping, Method, PAGE_BYTES, Quant, Quantization, Transfer, fits_sram, is_hbm,
    is_legal_convert, is_legal_mapping, same_mapping, schema_json, slice_bytes, sram_pages,
};

macro_rules! impl_plain_env {
    (
        [$($lt:lifetime),* ; $($gen:tt)*]
        for $self_ty:ty,
        input = $input:ty,
        output = $output:ty,
        default_method = $method:ty
        $(where $($where_clause:tt)+)?
    ) => {
        impl<$($lt,)* $($gen)*> crate::Module<$input, (), &mut ()> for $self_ty
        $(where $($where_clause)+)?
        {
            type Output = $output;

            #[inline(always)]
            fn forward(
                &self,
                device: &mut furiosa_opt_std::prelude::Device,
                _: (),
                state: &mut (),
                input: $input,
            ) -> Self::Output {
                crate::Module::forward(self, device, <$method>::default(), state, input)
            }
        }

        impl<'env_ref, $($lt,)* EnvRef: ?Sized, $($gen)*>
            crate::Module<$input, &'env_ref EnvRef, &mut ()> for $self_ty
        $(where $($where_clause)+)?
        {
            type Output = $output;

            #[inline(always)]
            fn forward(
                &self,
                device: &mut furiosa_opt_std::prelude::Device,
                _: &'env_ref EnvRef,
                state: &mut (),
                input: $input,
            ) -> Self::Output {
                crate::Module::forward(self, device, <$method>::default(), state, input)
            }
        }

        impl<$($lt,)* EnvA, EnvB, $($gen)*> crate::Module<$input, (EnvA, EnvB), &mut ()> for $self_ty
        $(where $($where_clause)+)?
        {
            type Output = $output;

            #[inline(always)]
            fn forward(
                &self,
                device: &mut furiosa_opt_std::prelude::Device,
                _: (EnvA, EnvB),
                state: &mut (),
                input: $input,
            ) -> Self::Output {
                crate::Module::forward(self, device, <$method>::default(), state, input)
            }
        }

        impl<$($lt,)* EnvA, EnvB, EnvC, $($gen)*>
            crate::Module<$input, (EnvA, EnvB, EnvC), &mut ()> for $self_ty
        $(where $($where_clause)+)?
        {
            type Output = $output;

            #[inline(always)]
            fn forward(
                &self,
                device: &mut furiosa_opt_std::prelude::Device,
                _: (EnvA, EnvB, EnvC),
                state: &mut (),
                input: $input,
            ) -> Self::Output {
                crate::Module::forward(self, device, <$method>::default(), state, input)
            }
        }
    };
    (
        [$($gen:tt)*]
        for $self_ty:ty,
        input = $input:ty,
        output = $output:ty,
        default_method = $method:ty
        $(where $($where_clause:tt)+)?
    ) => {
        $crate::schedule::algebra::impl_plain_env!(
            [; $($gen)*]
            for $self_ty,
            input = $input,
            output = $output,
            default_method = $method
            $(where $($where_clause)+)?
        );
    };
}

pub(crate) use impl_plain_env;
