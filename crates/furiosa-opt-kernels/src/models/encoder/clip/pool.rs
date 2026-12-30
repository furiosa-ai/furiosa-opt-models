//! Select the caller's pooling row, then apply the optional text projection.
use crate::Module;
use crate::functional::attention::table::Offset;
use crate::functional::embedding::gather::RowStorage;
use crate::modules::indexing::Gather;
use crate::primitives::hardware::layout::Single;
use crate::tensor::memory::Rows;
use furiosa_opt_std::prelude::*;

/// Select a caller-specified row, then apply the text projection.
#[derive(DeviceSend)]
pub struct Pool<Project> {
    /// Row selection by byte offset.
    pub select: Gather,
    /// Projection of the selected row, or identity for unprojected features.
    pub project: Project,
}

impl<Project> Pool<Project> {
    /// Pair the supplied projection with row selection by byte offset.
    pub fn new(project: Project) -> Self {
        Self {
            select: Gather,
            project,
        }
    }
}

impl<Width: AxisName, Output: AxisName, Project> Module<&Context<Width>> for Pool<Project>
where
    Project: Module<Rows<f32, Single, Width>, Output = Rows<f32, Single, Output>>,
{
    type Output = Rows<f32, Single, Output>;

    fn forward(&self, device: &mut Device, context: &Context<Width>) -> Self::Output {
        let selected = self
            .select
            .forward(&mut *device, (&context.hidden, &context.offset));
        self.project.forward(device, selected)
    }
}

impl<Width: AxisName, Size: AxisName, Count: AxisName, Project>
    Module<(&Rows<f32, Count, Width>, &Offset)> for Pool<Project>
where
    Project: Module<Rows<f32, Single, Width>, Output = Rows<f32, Single, Size>>,
{
    type Output = Rows<f32, Single, Size>;

    fn forward(
        &self,
        device: &mut Device,
        input: (&Rows<f32, Count, Width>, &Offset),
    ) -> Self::Output {
        let selected = self.select.forward(&mut *device, input);
        self.project.forward(device, selected)
    }
}

/// Opaque row storage for the device entry; compositions may pass sized rows and an offset.
#[derive(DeviceSend)]
pub struct Context<Width: AxisName> {
    /// Contiguous feature rows whose count is determined by the caller.
    pub hidden: RowStorage<Width>,
    /// Byte offset of the selected row from the start of `hidden`.
    pub offset: Offset,
}
