import numpy as np
import pytest
import torch

from trellis_studio.editing import retained_mask, region_mask, tint_colors, transform_components, region_weights, rf_section_mask, mesh_brush_weights
from trellis_studio.schemas import EditOptions, MeshBrushStroke


def test_region_keep_and_remove_select_only_box_points():
    points = torch.tensor([[0., 0., 0.], [.3, 0., 0.], [.6, 0., 0.], [0., 0., .4]])
    base = EditOptions(region_enabled=True, region_x=0, region_width=.5,
                       region_depth=.5, region_height=.5)
    keep, count = retained_mask(points, base.model_copy(update={"region_action": "keep"}))
    remove, _ = retained_mask(points, base.model_copy(update={"region_action": "remove"}))
    assert keep.tolist() == [True, False, False, False]
    assert remove.tolist() == [False, True, True, True]
    assert count == 1
    tint, _ = retained_mask(points, base.model_copy(update={"region_action": "tint"}))
    assert tint.tolist() == [True, True, True, True]


def test_crop_and_region_are_combined_before_reporting_selection():
    points = torch.tensor([[0., 0., -.4], [0., 0., 0.], [0., 0., .4]])
    edits = EditOptions(region_enabled=True, region_z=0, region_height=.3,
                        crop_min=-.2, crop_max=.2)
    mask, count = retained_mask(points, edits)
    assert mask.tolist() == [False, True, False]
    assert count == 1
    assert region_mask(points, edits).tolist() == [False, True, False]


def test_tint_leaves_points_outside_mask_unchanged():
    values = torch.full((3, 3), .5)
    mask = torch.tensor([False, True, False])
    result = tint_colors(values, mask, EditOptions(tint="#ff0000", tint_strength=.5))
    assert torch.equal(result[[0, 2]], values[[0, 2]])
    assert torch.allclose(result[1], torch.tensor([.75, .25, .25]))


def test_full_euler_transform_and_translation_are_finite():
    edits = EditOptions(rotation=90, rotation_x=30, rotation_y=-15,
                        translate_x=.1, translate_y=-.2, translate_z=.3)
    rotation, translation = transform_components(edits, device="cpu")
    assert rotation.shape == (3, 3)
    assert torch.allclose(rotation @ rotation.T, torch.eye(3), atol=1e-6)
    assert torch.allclose(translation, torch.tensor([.1, -.2, .3]))
    assert np.isfinite(rotation.numpy()).all()


def test_invalid_tint_is_rejected():
    with pytest.raises(Exception):
        EditOptions(tint="red")


def test_feathered_region_only_affects_a_ramped_local_band():
    points=torch.tensor([[0.,0.,0.],[.25,0.,0.],[.4375,0.,0.],[.5,0.,0.],[.7,0.,0.]])
    edits=EditOptions(region_enabled=True,region_width=1,region_depth=1,region_height=1,region_feather=.25)
    weights=region_weights(points,edits)
    assert torch.allclose(weights,torch.tensor([1.,1.,.5,0.,0.]),atol=1e-5)


def test_rf_section_uses_physical_axis_and_does_not_mutate_coordinates():
    points=torch.tensor([[-.4,0,0.],[0.,0,0.],[.4,0,0.]])
    edits=EditOptions(rf_section_enabled=True,rf_section_axis='x',rf_section_center=0,rf_section_width=.2)
    before=points.clone()
    assert rf_section_mask(points,edits).tolist()==[False,True,False]
    assert torch.equal(points,before)


def test_surface_brush_spheres_form_a_smooth_union():
    points=torch.tensor([[0.,0.,0.],[.05,0.,0.],[.1,0.,0.],[.3,0.,0.]])
    strokes=[MeshBrushStroke(center=(0,0,0),radius=.05),
             MeshBrushStroke(center=(.1,0,0),radius=.05)]
    weights=mesh_brush_weights(points,strokes,feather=.5)
    assert torch.allclose(weights,torch.tensor([1.,1.,1.,0.]),atol=1e-5)
    assert torch.equal(mesh_brush_weights(points,[],.25),torch.zeros(4))

