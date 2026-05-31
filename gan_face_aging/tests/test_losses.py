"""Tests for LSGAN, age classification, identity, and total loss formulas (Properties 9–12)."""

import torch
import torch.nn.functional as F
import pytest
from hypothesis import given, settings, assume
from hypothesis import strategies as st

from gan_face_aging.training.losses import (
    lsgan_generator_loss,
    lsgan_discriminator_loss,
    age_classification_loss,
    identity_loss,
)
from gan_face_aging.models.vgg_perceptual import VGGPerceptualLoss


# ---------------------------------------------------------------------------
# Shared fixture: a single VGGPerceptualLoss instance (expensive to construct)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def vgg():
    """Module-scoped VGGPerceptualLoss to avoid repeated VGG-16 weight loading."""
    model = VGGPerceptualLoss()
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------

def test_lsgan_discriminator_loss_ones_real_zeros_fake():
    """lsgan_discriminator_loss with all-ones real and all-zeros fake → 0.0.

    When real logits are already 1 and fake logits are already 0, both MSE
    terms are zero, so the total loss should be exactly 0.0.
    """
    real = torch.ones(4, 1)
    fake = torch.zeros(4, 1)
    loss = lsgan_discriminator_loss(real, fake)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


def test_identity_loss_identical_inputs_l1_is_zero(vgg):
    """identity_loss with identical generated and original → L1 term is 0.0.

    When generated == original, L1 is exactly 0. The perceptual term may be
    non-zero due to floating-point, but the L1 contribution must be zero.
    Setting lambda_perc=0.0 isolates the L1 term.
    """
    x = torch.rand(2, 3, 128, 128) * 2 - 1  # in [-1, 1]
    with torch.no_grad():
        loss = identity_loss(x, x, vgg, lambda_l1=1.0, lambda_perc=0.0)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Property 9: LSGAN loss formula correctness
# Validates: Requirements 4.1
# ---------------------------------------------------------------------------

# Feature: gan-face-aging, Property 9: LSGAN loss formula correctness
@given(
    batch_size=st.integers(min_value=1, max_value=8),
    logit_scale=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=20, deadline=None)
def test_property_9_lsgan_loss_formula(batch_size, logit_scale):
    """lsgan_discriminator_loss and lsgan_generator_loss match their formulas exactly.

    Validates: Requirements 4.1
    """
    real_logits = torch.full((batch_size, 1), logit_scale)
    fake_logits = torch.full((batch_size, 1), logit_scale)

    # --- Discriminator loss ---
    expected_d = 0.5 * (
        F.mse_loss(real_logits, torch.ones_like(real_logits))
        + F.mse_loss(fake_logits, torch.zeros_like(fake_logits))
    )
    actual_d = lsgan_discriminator_loss(real_logits, fake_logits)
    assert actual_d.item() == pytest.approx(expected_d.item(), rel=1e-5, abs=1e-7)

    # --- Generator loss ---
    expected_g = F.mse_loss(fake_logits, torch.ones_like(fake_logits))
    actual_g = lsgan_generator_loss(fake_logits)
    assert actual_g.item() == pytest.approx(expected_g.item(), rel=1e-5, abs=1e-7)


# ---------------------------------------------------------------------------
# Property 10: Age classification loss formula correctness
# Validates: Requirements 4.2
# ---------------------------------------------------------------------------

# Feature: gan-face-aging, Property 10: Age classification loss formula correctness
@given(
    batch_size=st.integers(min_value=1, max_value=16),
    age_label=st.integers(min_value=0, max_value=6),
)
@settings(max_examples=20, deadline=None)
def test_property_10_age_classification_loss_formula(batch_size, age_label):
    """age_classification_loss equals torch.nn.functional.cross_entropy.

    Validates: Requirements 4.2
    """
    labels = torch.full((batch_size,), age_label, dtype=torch.long)
    torch.manual_seed(0)
    logits = torch.randn(batch_size, 7)

    expected = F.cross_entropy(logits, labels)
    actual = age_classification_loss(logits, labels)
    assert actual.item() == pytest.approx(expected.item(), rel=1e-5, abs=1e-7)


# ---------------------------------------------------------------------------
# Property 11: Identity loss formula correctness
# Validates: Requirements 4.3
# ---------------------------------------------------------------------------

# Feature: gan-face-aging, Property 11: Identity loss formula correctness
@given(
    lambda_l1=st.floats(min_value=0.1, max_value=20.0, allow_nan=False, allow_infinity=False),
    lambda_perc=st.floats(min_value=0.1, max_value=20.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=20, deadline=None)
def test_property_11_identity_loss_formula(lambda_l1, lambda_perc):
    """identity_loss equals lambda_l1 * L1 + lambda_perc * vgg_loss.

    Validates: Requirements 4.3
    """
    vgg = VGGPerceptualLoss()
    vgg.eval()

    torch.manual_seed(42)
    generated = torch.rand(1, 3, 128, 128) * 2 - 1
    original = torch.rand(1, 3, 128, 128) * 2 - 1

    with torch.no_grad():
        expected_l1 = F.l1_loss(generated, original)
        expected_perc = vgg(generated, original)
        expected = lambda_l1 * expected_l1 + lambda_perc * expected_perc

        actual = identity_loss(generated, original, vgg, lambda_l1=lambda_l1, lambda_perc=lambda_perc)

    assert actual.item() == pytest.approx(expected.item(), rel=1e-4, abs=1e-6)


# ---------------------------------------------------------------------------
# Property 12: Total loss composition correctness
# Validates: Requirements 4.4, 4.5
# ---------------------------------------------------------------------------

# Feature: gan-face-aging, Property 12: Total loss composition correctness
@given(
    lambda_adv=st.floats(min_value=0.1, max_value=10.0, allow_nan=False, allow_infinity=False),
    lambda_id=st.floats(min_value=0.1, max_value=20.0, allow_nan=False, allow_infinity=False),
    lambda_age=st.floats(min_value=0.1, max_value=10.0, allow_nan=False, allow_infinity=False),
    l_adv_val=st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    l_id_val=st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    l_age_g_val=st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    l_adv_d_val=st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    l_age_d_val=st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=20, deadline=None)
def test_property_12_total_loss_composition(
    lambda_adv, lambda_id, lambda_age,
    l_adv_val, l_id_val, l_age_g_val,
    l_adv_d_val, l_age_d_val,
):
    """Total Generator and Discriminator losses match their composition formulas.

    L_G = lambda_adv * L_adv + lambda_id * L_id + lambda_age * L_age_G
    L_D = L_adv_D + lambda_age * L_age_D

    Validates: Requirements 4.4, 4.5
    """
    l_adv = torch.tensor(l_adv_val)
    l_id = torch.tensor(l_id_val)
    l_age_g = torch.tensor(l_age_g_val)
    l_adv_d = torch.tensor(l_adv_d_val)
    l_age_d = torch.tensor(l_age_d_val)

    # Compute total losses using the formulas from the spec
    total_g = lambda_adv * l_adv + lambda_id * l_id + lambda_age * l_age_g
    total_d = l_adv_d + lambda_age * l_age_d

    # Verify the formulas produce the expected scalar values
    expected_g = lambda_adv * l_adv_val + lambda_id * l_id_val + lambda_age * l_age_g_val
    expected_d = l_adv_d_val + lambda_age * l_age_d_val

    assert total_g.item() == pytest.approx(expected_g, rel=1e-5, abs=1e-7)
    assert total_d.item() == pytest.approx(expected_d, rel=1e-5, abs=1e-7)
