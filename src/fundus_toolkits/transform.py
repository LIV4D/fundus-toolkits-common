from __future__ import annotations

import copy
import warnings
from functools import partial
from typing import Literal, Mapping, Optional, Self, Type

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from glakit.geometry import (
    IntRect,
    Point,
    PointArray,
    PointArrayLike,
    PointLike,
    VectorMap,
    VectorMapLike,
    as_point,
    as_points,
    as_vector_map,
)
from glakit.safe_import import import_cv2
from glakit.transform import (
    AffineTransform,
    FlipTransform,
    IdentityTransform,
    InverseTransform,
    ResizeTranslation,
    SimilarityTransform,
    Transform,
    TransformComposition,
    Translation,
    np_short_format,
)
from glakit.typing import Float1DArray, Float2DArray, Float2DArrayLike, Float32PairMap, Indices, as_float_2d

from .utils.torch import grid_indices, torch_interp_bilinear


class RadialToRadialTransform(Transform):
    """A projection modeling two radial quadratic distortions and a homography between them. The radial transformation is defined as:
        p_observed = (1 + k*||p_flat - center||^2) * (p_flat - center) + center
    where ``p_flat`` are points in a flat coordinate system, center is the coordinate of the optical center of the fundus image, k is the radial distortion coefficient and ``p_observed`` are the points distorted by the lens of the camera, the lens of the eye and the spherical shape of the eye, namely the points as observed in the fundus image.

    This projection flatten the input coordinates, applies a homography and then applies the radial distortion again. It can be used to model the transformation between two fundus images with different optical centers and/or different radial distortions.

    Example
    -------
    >>> T = RadialToRadial(center_src=(100, 100), k_src=1e-6, center_dst=(120, 80), k_dst=2e-6, H=np.array([[1, 0.1], [0.1, 1]]), t=np.array([10, -5]))
    >>> src = np.array([[100, 100], [150, 100], [100, 150]])
    >>> dst = T.transform(src)
    >>> np.allclose(T.invert().transform(dst), src)
    True
    """  # noqa: E501

    center_src: Point
    center_dst: Point
    H: Float2DArray
    t: Point
    k_src: float
    k_dst: float

    def __init__(
        self,
        center_src: PointLike,
        center_dst: PointLike,
        H: Optional[Float2DArrayLike] = None,
        t: Optional[PointLike] = None,
        k_src: float = 0,
        k_dst: float = 0,
    ) -> None:
        self.center_src = as_point(center_src)
        self.k_src = k_src
        self.center_dst = as_point(center_dst)
        self.k_dst = k_dst
        if abs(k_dst) > self.k_bound(self.center_dst):
            warnings.warn(
                "k_dst is too large and may cause numerical instability."
                f"It should be less than {self.k_bound(self.center_dst)}",
                stacklevel=2,
            )
        if abs(k_src) > self.k_bound(self.center_src):
            warnings.warn(
                "k_src is too large and may cause numerical instability."
                f"It should be less than {self.k_bound(self.center_src)}",
                stacklevel=2,
            )

        if H is not None:
            H = as_float_2d(H)
            assert H.shape == (2, 2), "H must be a 2x2 matrix"
            self.H = H
        else:
            self.H = np.eye(2)  # type: ignore
        self.t = as_point(t) if t is not None else np.zeros((2,))  # type: ignore
        super().__init__()

    def _to_dict(self):
        return {
            "center_src": self.center_src.tolist(),
            "k_src": self.k_src,
            "center_dst": self.center_dst.tolist(),
            "k_dst": self.k_dst,
            "H": self.H.tolist(),
            "t": self.t.tolist(),
        }

    def __repr__(self) -> str:
        return f"RadialToRadial(center_src={self.center_src}, k_src={self.k_src}, center_dst={self.center_dst}, k_dst={self.k_dst}, H={self.H}, t={self.t})"  # noqa: E501

    def __str__(self) -> str:
        return f"RadialToRadial(center_src={np_short_format(self.center_src)}, k_src={self.k_src}, center_dst={np_short_format(self.center_dst)}, k_dst={self.k_dst}, H={np_short_format(self.H)}, t={np_short_format(self.t)})"  # noqa: E501

    def __eq__(self, value: object) -> bool:
        if not isinstance(value, RadialToRadialTransform):
            return False
        return bool(
            np.allclose(self.center_src, value.center_src)
            and np.allclose(self.center_dst, value.center_dst)
            and np.allclose(self.H, value.H)
            and np.allclose(self.t, value.t)
            and np.isclose(self.k_src, value.k_src)
            and np.isclose(self.k_dst, value.k_dst)
        )

    def is_identity(self) -> bool:
        return bool(self.k_src == self.k_dst == 0 and np.allclose(self.H, np.eye(2)) and np.allclose(self.t, 0))

    @property
    def is_yx_independent(self) -> bool:
        return bool(np.allclose(self.H[[0, 1], [1, 0]], [0, 0]))

    def invert(self) -> Self:
        invH = np.linalg.inv(self.H)
        invt = -invH @ self.t
        return self.__class__(
            center_src=self.center_dst,
            k_src=self.k_dst,
            center_dst=self.center_src,
            k_dst=self.k_src,
            H=invH,
            t=invt,
        )

    def transform(self, src: PointArrayLike) -> PointArray:
        src = as_points(src)
        src_centered = src - self.center_src
        r_src_sqr = np.square(src_centered).sum(axis=1, keepdims=True)
        src_flat = src_centered / (1 + self.k_src * r_src_sqr)
        dst_flat = src_flat @ self.H.T + self.t
        r_dst_flat = np.linalg.norm(dst_flat, axis=1, keepdims=True)
        r_dst = self.r_flat_to_spheric(r_dst_flat, self.k_dst)
        dst = dst_flat * (1 + self.k_dst * np.square(r_dst))
        return dst + self.center_dst

    def _compose(self, T1: Transform) -> Transform | None:
        if isinstance(T1, RadialToRadialTransform) and self.k_dst == 0 and T1.k_src == 0:
            # Composable only if this projection has no dst radial distortion and T1 as no src radial distortion
            H = T1.H @ self.H
            dC = self.center_dst - T1.center_src
            t = T1.H @ (self.t + dC) + T1.t
            return RadialToRadialTransform(
                center_src=self.center_src, k_src=self.k_src, center_dst=T1.center_dst, k_dst=T1.k_dst, H=H, t=t
            )
        return super()._compose(T1)

    def split_spheric_projections(self) -> tuple[RadialToRadialTransform, RadialToRadialTransform]:
        """Splits this projection into two projections: one from the source to a flat coordinate system and one from the flat coordinate system to the destination.

        Returns
        -------
        tuple[RadialToRadial, RadialToRadial]
            The two projections: (src_to_flat, flat_to_dst)

        Example
        -------
        >>> T = RadialToRadial(center_src=(100, 100), k_src=1e-6, center_dst=(120, 80), k_dst=2e-6, H=np.array([[1, 0.1], [0.1, 1]]), t=np.array([10, -5]))
        >>> T1, T2 = T.split_spheric_projections()
        >>> T1.compose(T2.invert()) == T
        True

        """  # noqa: E501
        src_to_flat = RadialToRadialTransform(
            center_src=self.center_src,
            k_src=self.k_src,
            center_dst=np.zeros(2),
            k_dst=0,
            H=self.H,
            t=self.t,
        )
        dst_to_flat = RadialToRadialTransform(
            center_src=self.center_dst,
            k_src=self.k_dst,
            center_dst=np.zeros(2),
            k_dst=0,
            H=np.eye(2),  # type: ignore
            t=np.zeros(2),  # type: ignore
        )
        return src_to_flat, dst_to_flat

    @staticmethod
    def _deformation_error(
        H: Float2DArray,
        t: Point,
        k_src: float,
        k_dst: float,
        src_centered: PointArray,
        dst_centered: PointArray,
        r_src_sqr: Float1DArray,
        r_dst_sqr: Float1DArray,
    ) -> Float1DArray:
        src_flat = src_centered / (1 + k_src * r_src_sqr[:, None])
        dst_flat = dst_centered / (1 + k_dst * r_dst_sqr[:, None])
        return np.linalg.norm(src_flat @ H.T + t - dst_flat, axis=1)

    @staticmethod
    def linear_estimator_H_t(
        src_centered: PointArray,
        dst_centered: PointArray,
        r_src_sqr: Float1DArray,
        r_dst_sqr: Float1DArray,
        k_src: float,
        k_dst: float,
    ) -> tuple[Float2DArray, Point]:
        N = src_centered.shape[0]
        src_flat = src_centered / (1 + k_src * r_src_sqr[:, None])
        dst_flat = dst_centered / (1 + k_dst * r_dst_sqr[:, None])
        X = np.linalg.lstsq(np.concatenate([src_flat, np.ones((N, 1))], axis=1), dst_flat, rcond=None)[0]
        return X[:2, :2].T, X[2]  # type: ignore

    @staticmethod
    def linear_estimator_k(
        src_centered: PointArray,
        dst_centered: PointArray,
        r_src_sqr: Float1DArray,
        r_dst_sqr: Float1DArray,
        H: Float2DArray,
        t: Point,
    ) -> tuple[float, float]:
        p1, p2 = src_centered, dst_centered
        r1_sqr, r2_sqr = r_src_sqr[:, None], r_dst_sqr[:, None]

        M12y, M12x = (r1_sqr * r2_sqr * t).T  # (r1_sqr * r2_sqr * -t).T
        M1y, M1x = (r1_sqr * (t - p2)).T  # (r1_sqr * (p2 - t)).T
        H_p1 = p1 @ H.T + t
        M2y, M2x = (r2_sqr * H_p1).T
        M0y, M0x = (p2 - H_p1).T
        A = np.stack([M1x / M12x - M1y / M12y, M2x / M12x - M2y / M12y], axis=1)
        b = M0x / M12x - M0y / M12y
        k1, k2 = np.linalg.lstsq(A, b)[0]
        return k1, k2

    @staticmethod
    def linear_estimator_k_H_t(
        src_centered: PointArray,
        dst_centered: PointArray,
        r_src_sqr: Float1DArray,
        r_dst_sqr: Float1DArray,
    ) -> tuple[float, float, Float2DArray, Point]:
        N = src_centered.shape[0]
        p1, p2 = src_centered, dst_centered
        r1_sqr, r2_sqr = r_src_sqr, r_dst_sqr

        r1_r2_sqr = r1_sqr * r2_sqr
        p1y, p1x = p1.T
        p2y, p2x = p2.T

        # Ay = [r1_r2_sqr, r1_sqr, r1_sqr * p2y, r2_sqr, -r2_sqr * p1y, -r2_sqr * p1x, -p1y, -p1x, np.ones(N)]
        # Ax = [r1_r2_sqr, r1_sqr, r1_sqr * p2x, r2_sqr, -r2_sqr * p1x, -r2_sqr * p1y, -p1x, -p1y, np.ones(N)]
        # by, bx = -p2.T
        #     k1 k2 t  , k1 t  ,       k1     ,  k2 t ,        k2   ,       h11   ,  H ,  H ,    t
        Ay = [r1_r2_sqr, r1_sqr, -r1_sqr * p2y, r2_sqr, r2_sqr * p1y, r2_sqr * p1x, p1y, p1x, np.ones(N)]
        Ax = [r1_r2_sqr, r1_sqr, -r1_sqr * p2x, r2_sqr, r2_sqr * p1x, r2_sqr * p1y, p1x, p1y, np.ones(N)]
        by, bx = p2.T
        k1k2ty, k1ty, k1_, k2ty, k2h11, k2h12, h11, h12, ty = np.linalg.lstsq(np.stack(Ay, axis=1), by)[0]
        k1k2tx, k1tx, k1, k2tx, k2h22, k2h21, h22, h21, tx = np.linalg.lstsq(np.stack(Ax, axis=1), bx)[0]
        k2 = k2h11 / h11
        H = np.array([[h11, h12], [h21, h22]])
        t = np.array([ty, tx])
        return k1, k2, H, t  # type: ignore

    @staticmethod
    def r_flat_to_spheric(r_flat: Float2DArrayLike, k: float) -> Float2DArray:
        r_flat = as_float_2d(r_flat)
        if k == 0:
            return r_flat
        r_spheric: Float2DArray = np.zeros_like(r_flat)
        mask = r_flat > 0
        r_flat = r_flat[mask]
        r_spheric[mask] = (1 - np.sqrt(1 - 4 * k * r_flat**2)) / (2 * k * r_flat)
        return r_spheric

    @staticmethod
    def k_bound(C):
        return 0.2 / (1 + np.sum(C**2))

    def clip_k(self, k_src: float, k_dst: float, same_k: bool = False) -> tuple[float, float]:
        k_bound_src = self.k_bound(self.center_src)
        k_bound_dst = self.k_bound(self.center_dst)
        k_src_clipped = np.clip(k_src, -k_bound_src, k_bound_src)
        k_dst_clipped = np.clip(k_dst, -k_bound_dst, k_bound_dst)
        if same_k:
            k_src_clipped = k_dst_clipped = (k_src_clipped + k_dst_clipped) / 2
        return k_src_clipped, k_dst_clipped

    @classmethod
    def fit(
        cls,
        src: PointArrayLike,
        dst: PointArrayLike,
        *,
        center_src: Optional[PointLike] = None,
        center_dst: Optional[PointLike] = None,
        same_k: bool = False,
        verbose: bool = False,
        max_iter: int = 50,
        tol: float = 0.01,
        rel_tol: float = 0.01,
    ) -> tuple[Self, float]:
        """
        Fits the radial projection model to the given source and destination points.

        Parameters
        ----------
        src : PointArrayLike
            The source points coordinates (N x 2) where N is the number of points.
        dst : PointArrayLike
            The destination points coordinates (N x 2) where N is the number of points.
        center_src : Optional[PointLike], optional
            The center of the radial distortion in the source image. If None (by default), it is set to the mean of the source points.
        center_dst : Optional[PointLike], optional
            The center of the radial distortion in the destination image. If None (by default), it is set to the mean of the destination points.
        same_k : bool, optional
            Whether to constrain the radial distortion coefficients of the source and destination images to be the same. Default is False.

        Returns
        -------
        Self
            The fitted RadialToRadial projection model.

        float
            The mean squared error of the fitted model on the given points.

        Example
        -------
        >>> T_true = RadialToRadial(center_src=(100, 100), center_dst=(120, 80), H=np.array([[1, 0.1], [0.1, 1]]), t=np.array([10, -5]), k_src=0, k_dst=0)
        >>> src = np.random.rand(100, 2) * 200
        >>> dst = T_true.transform(src) + np.random.randn(100, 2)
        >>> T_fitted, mse = RadialToRadial.fit(src, dst, center_src=(100,100), center_dst=(120,80))
        >>> T_fitted == T_true
        True

        """  # noqa: E501
        from scipy.optimize import least_squares as scipy_least_squares

        src = as_points(src)
        dst = as_points(dst)
        C_src = as_point(center_src) if center_src is not None else src.mean(axis=0)
        C_dst = as_point(center_dst) if center_dst is not None else dst.mean(axis=0)

        src_centered = src - C_src
        dst_centered = dst - C_dst
        r_src_sqr = src_centered.sqr_norm
        r_dst_sqr = dst_centered.sqr_norm

        k_src, k_dst, H, t = cls.linear_estimator_k_H_t(src_centered, dst_centered, r_src_sqr, r_dst_sqr)
        T = cls(center_src=C_src, center_dst=C_dst, H=H, t=t)
        T.k_src, T.k_dst = T.clip_k(k_src, k_dst, same_k=same_k)

        def opti_k(k):
            k_src, k_dst = k
            return cls._deformation_error(T.H, T.t, k_src, k_dst, src_centered, dst_centered, r_src_sqr, r_dst_sqr)

        lm_optimizer = partial(scipy_least_squares, method="lm")

        err = cls._deformation_error(H, t, k_src, k_dst, src_centered, dst_centered, r_src_sqr, r_dst_sqr)
        best_err = np.square(err).mean()
        best_i = 0
        bestT = copy.copy(T)
        last_err = np.inf
        for i in range(max_iter):
            # Optimize H and t with fixed k
            T.H, T.t = T.linear_estimator_H_t(src_centered, dst_centered, r_src_sqr, r_dst_sqr, T.k_src, T.k_dst)

            # Optimize k_src and k_dst with fixed H and t
            k = T.linear_estimator_k(src_centered, dst_centered, r_src_sqr, r_dst_sqr, T.H, T.t)
            k_optimizer = lm_optimizer(opti_k, x0=k)
            T.k_src, T.k_dst = T.clip_k(*k_optimizer.x, same_k=same_k)
            err = k_optimizer.cost

            if err < best_err:
                best_err = err
                best_i = i
                bestT = copy.copy(T)

            if err < tol and (last_err - err) / last_err < rel_tol:
                break
            last_err = err
        else:
            if verbose:
                print("Warning: RadialToRadial.fit did not converge")
        if verbose:
            print(f"RadialToRadial.fit converged in {best_i} iterations with error {best_err}")

        def opti_k_H_t(k_Ht):
            k_src, k_dst = k_Ht[:2]
            H, t = k_Ht[2:6].reshape(2, 2), k_Ht[6:]
            return cls._deformation_error(H, t, k_src, k_dst, src_centered, dst_centered, r_src_sqr, r_dst_sqr)

        T = copy.copy(bestT)
        k_Ht = np.concatenate([[T.k_src, T.k_dst], T.H.flatten(), T.t])
        final_optimizer = lm_optimizer(opti_k_H_t, x0=k_Ht)
        T.k_src, T.k_dst = T.clip_k(*final_optimizer.x[:2], same_k=same_k)
        T.H, T.t = final_optimizer.x[2:6].reshape(2, 2), final_optimizer.x[6:]
        if final_optimizer.cost > best_err:
            if verbose:
                print("Warning: RadialToRadial.fit final optimization did not improve the error")
            T = bestT
        return T, T.quadratic_error(src, dst, mean=True)


class QuadraticTransform(Transform):
    """
    A quadratic projection model that maps points from a source to a destination using a quadratic transformation.

    The transformation is defined as:
        dst = [Q, H, t] @ [src.y², src.x², src.x*src.y, src.y, src.x, 1].T

    """

    def __init__(self, Q: Float2DArrayLike, H: Float2DArrayLike, t: PointLike) -> None:
        Q, H, t = as_float_2d(Q), as_float_2d(H), as_point(t)
        assert Q.shape == (2, 3) and H.shape == (2, 2) and t.shape == (2,), (
            "Q must be a 2x3 matrix, H must be a 2x2 matrix and t must be a 2D vector"
        )
        self.Q = Q
        self.H = H
        self.t = t
        self._inverse_transform: Literal[False] | None | QuadraticTransform = False
        super().__init__()

    def __repr__(self) -> str:
        return f"QuadraticProjection(Q={self.Q}, H={self.H}, t={self.t})"

    def __str__(self) -> str:
        return f"Quadratic(Q={np_short_format(self.Q)}, H={np_short_format(self.H)}, t={np_short_format(self.t)})"

    def __eq__(self, value: object) -> bool:
        if not isinstance(value, QuadraticTransform):
            return False
        return bool(np.allclose(self.Q, value.Q) and np.allclose(self.H, value.H) and np.allclose(self.t, value.t))

    def is_identity(self) -> bool:
        return bool(np.all(self.Q == 0) and np.all(self.H == np.eye(2)) and np.all(self.t == 0))

    @property
    def is_inverse_exact(self) -> bool:
        return False

    @classmethod
    def fit(cls, src: PointArrayLike, dst: PointArrayLike) -> tuple[Self, float]:
        src, dst = as_points(src), as_points(dst)
        src_y = src[:, 0]
        src_x = src[:, 1]
        src_ = np.stack((src_y**2, src_x**2, src_x * src_y, src_y, src_x, np.ones((src.shape[0],))), axis=1)
        X, _, _, _ = np.linalg.lstsq(src_, dst, rcond=None)
        Q, R, t = X[:3].T, X[3:5].T, X[5]

        # if np.any(abs(Q) > 1e-5):
        error = np.sum((dst - src_ @ X) ** 2, axis=1)
        return cls(Q, R, t), np.mean(error)
        # else:
        #    T = AffineProjection(R.T, t)
        #    return T, np.mean(T.quadratic_error(src, dst))

    def transform(self, src: PointArrayLike) -> PointArray:
        src = as_points(src)
        src_y, src_x = src[:, 0], src[:, 1]
        src_yy_xx_yx = np.stack((src_y**2, src_x**2, src_x * src_y), axis=1)
        return (self.Q @ src_yy_xx_yx.T + self.H @ src.T + self.t[:, None]).T  # type: ignore

    def jacobian(self, src: PointArrayLike) -> PointArray:
        src = as_points(src)
        return self.H[None, :, :] + (self.Q[None, :, 2, None] + 2 * self.Q[None, :, :2]) * src[:, None, :]  # type: ignore

    def _eval_inverse_transform(self) -> QuadraticTransform | None:
        # Sample points to estimate the inverse transformation
        src: PointArray = np.mgrid[0:1000:100, 0:1000:100].astype(np.float64).reshape(2, -1).T  # type: ignore
        dst = self.transform(src)
        invT, error = QuadraticTransform.fit(dst, src)
        invT._inverse_transform = self
        return None if error > 1 else invT

    def transform_inverse_newton(self, dst: PointArray) -> PointArray:
        # initial guess using only the affine part
        x = AffineTransform(self.H, self.t).transform_inverse(dst)

        NITERS = 20
        TOL = 1

        # Newton's method
        for _ in range(NITERS):
            p = self.transform(x)
            t = dst - p
            if np.all(np.linalg.norm(t, axis=-1) < TOL):
                break

            J = self.jacobian(x)
            dx = np.linalg.solve(J, t)
            x += dx
            if np.all(np.linalg.norm(dx, axis=-1) < TOL):
                break

        return x

    def transform_inverse(self, dst: PointArrayLike) -> PointArray:
        dst = as_points(dst)
        if self._inverse_transform is False:
            self._inverse_transform = self._eval_inverse_transform()
        if self._inverse_transform is None:
            return self.transform_inverse_newton(dst)
        return self._inverse_transform.transform(dst)


class ElasticTransform(Transform):
    def __init__(self, displacement: VectorMapLike, reversed: bool = False) -> None:
        self.displacement = as_vector_map(displacement)
        self.reversed = reversed
        super().__init__()

    def __repr__(self) -> str:
        return f"ElasticProjection(displacement: {self.displacement.shape})"

    def __str__(self) -> str:
        return "Elastic"

    def __eq__(self, value: object) -> bool:
        if not isinstance(value, ElasticTransform):
            return False
        return bool(np.allclose(self.displacement, value.displacement) and self.reversed == value.reversed)

    @classmethod
    def random(
        cls,
        shape: tuple[int, int],
        displacement_std: float = 10,
        smoothing_size: Optional[float] = 2,
        *,
        rng: Optional[np.random.Generator] = None,
        reversed: bool = True,
    ) -> Self:
        if rng is None:
            rng = np.random.default_rng()
        if smoothing_size is not None and smoothing_size <= 0:
            smoothing_size = None
        subsampling = smoothing_size // 2 if smoothing_size is not None else 1
        disp_map_shape = (int(shape[0] // subsampling), int(shape[1] // subsampling), 2)
        disp_map: Float32PairMap = rng.normal(0, displacement_std, size=disp_map_shape).astype(np.float32)  # type: ignore
        if smoothing_size is not None:
            cv2 = import_cv2()

            kernel = GAUSSIAN_KERNEL_5x5
            disp_map_: Float32PairMap = np.empty(shape + (2,), dtype=np.float32)  # type: ignore
            for i in range(2):
                smooth_disp = cv2.filter2D(disp_map[..., i], -1, kernel, borderType=cv2.BORDER_REPLICATE)
                disp_map_[..., i] = cv2.resize(smooth_disp, dsize=shape[::-1], interpolation=cv2.INTER_LINEAR)
            disp_map = disp_map_

        return cls(disp_map, reversed=reversed)

    @classmethod
    def fit(cls, src: PointArrayLike, dst: PointArrayLike) -> tuple[Self, float]:
        raise NotImplementedError("ElasticProjection does not implement the 'fit' method")

    def invert(self) -> Self:
        return type(self)(self.displacement, reversed=not self.reversed)

    def transform(self, src: PointArrayLike) -> PointArray:
        src = as_points(src)
        return self._transform(self.displacement, src, reversed=self.reversed)

    def transform_inverse(self, dst: PointArrayLike) -> PointArray:
        dst = as_points(dst)
        return self._transform(self.displacement, dst, reversed=not self.reversed)

    @classmethod
    def _transform[SRC_TYPE: VectorMap | PointArray](
        cls, displacement: VectorMap, src: SRC_TYPE | None = None, reversed: bool = False
    ) -> SRC_TYPE:
        try:
            import torch

            from fundus_vessels_toolkit.utils.cpp_extensions.fvt_cpp import (
                inverse_displacement,
                vec_bilinear_interpolate,
            )
        except ImportError:
            raise ImportError("ElasticTransform requires the 'fvt_cpp' extension module to be installed") from None
        disp_t = torch.from_numpy(displacement)

        if reversed:
            src_ = np.indices(displacement.shape[:2]).transpose(1, 2, 0) if src is None else src
            src_t = torch.from_numpy(src_.astype(np.float64)).reshape(-1, 2)

            # Inverse displacement field through fixed-point iteration
            inv_d = inverse_displacement(disp_t, src_t, 50, 0.5).numpy()

            return src + inv_d.reshape(src_.shape)
        else:

            def interp_displacement(pos: SRC_TYPE) -> SRC_TYPE:
                pos_t = torch.from_numpy(pos).to(torch.float32).reshape(-1, 2)
                return vec_bilinear_interpolate(disp_t, pos_t).numpy().astype(pos.dtype).reshape(pos.shape)

            if src is None:
                return np.indices(displacement.shape[:2]).transpose(1, 2, 0) + displacement  # type: ignore
            elif np.issubdtype(src.dtype, np.integer):
                src[..., 0] = np.clip(src[..., 0], 0, displacement.shape[0] - 1)  # type: ignore
                src[..., 1] = np.clip(src[..., 1], 0, displacement.shape[1] - 1)  # type: ignore
                return src + displacement[src[..., 0], src[..., 1]]  # type: ignore
            else:
                return src + interp_displacement(src)  # type: ignore

    def _warp[DTYPE: np.uint8 | np.float32](
        self, src_img: npt.NDArray[DTYPE], src_domain: IntRect, dst_domain: IntRect
    ) -> tuple[npt.NDArray[DTYPE], IntRect]:
        cv2 = import_cv2()

        grid = dst_domain.grid_indices(dtype=np.float32)
        src_remap = self._transform(self.displacement, src=grid, reversed=not self.reversed)
        if src_domain.top_left != (0, 0):
            src_remap -= src_domain.top_left.numpy().astype(np.float32)  # type: ignore
        return cv2.remap(src_img, src_remap[..., ::-1], None, cv2.INTER_LINEAR), dst_domain  # type: ignore


GAUSSIAN_KERNEL_5x5: npt.NDArray[np.float32] = (
    np.array(
        [[1, 4, 6, 4, 1], [4, 16, 24, 16, 4], [6, 24, 36, 24, 6], [4, 16, 24, 16, 4], [1, 4, 6, 4, 1]], dtype=np.float32
    )
    / 256.0
)


class ElasticTransformTorch(Transform):
    def __init__(self, displacement: torch.Tensor, reversed: bool = False) -> None:
        assert displacement.ndim == 3 and displacement.shape[0] == 2, "displacement must be a 2D map of 2D vectors"
        self.displacement = displacement

        self.reversed = reversed
        super().__init__()

    def __repr__(self) -> str:
        return f"ElasticProjection(displacement: {self.displacement.shape})"

    def __str__(self) -> str:
        return "Elastic"

    def __eq__(self, value: object) -> bool:
        if not isinstance(value, ElasticTransformTorch):
            return False
        return bool(torch.allclose(self.displacement, value.displacement) and self.reversed == value.reversed)

    @classmethod
    def random(
        cls,
        shape: tuple[int, int],
        displacement_std: float = 10,
        smoothing_size: Optional[float] = 2,
        *,
        rng: Optional[torch.Generator] = None,
        reversed: bool = True,
        cuda: bool = False,
    ) -> Self:
        device = torch.device("cuda") if cuda else torch.device("cpu")
        if smoothing_size is not None and smoothing_size <= 0:
            smoothing_size = None
        subsampling = smoothing_size // 2 if smoothing_size is not None else 1
        disp_map_shape = (2, int(shape[0] // subsampling), int(shape[1] // subsampling))
        disp_map = torch.normal(
            0, displacement_std, size=disp_map_shape, generator=rng, dtype=torch.float32, device=device
        )
        if smoothing_size is not None:
            global GAUSSIAN_KERNEL_5x5_TORCH
            if cuda != (GAUSSIAN_KERNEL_5x5_TORCH.device.type == "cuda"):
                GAUSSIAN_KERNEL_5x5_TORCH = GAUSSIAN_KERNEL_5x5_TORCH.to(device)
            disp_map = F.conv2d(disp_map[:, None, :, :], GAUSSIAN_KERNEL_5x5_TORCH[None, None, :, :], padding="same")
            disp_map = F.interpolate(disp_map, size=shape, mode="bicubic").squeeze(1)
        return cls(disp_map, reversed=reversed)

    @classmethod
    def fit(cls, src: PointArrayLike, dst: PointArrayLike) -> tuple[Self, float]:
        raise NotImplementedError("ElasticProjection does not implement the 'fit' method")

    def invert(self) -> Self:
        return type(self)(self.displacement, reversed=not self.reversed)

    def transform(self, src: PointArrayLike) -> PointArray:
        src = as_points(src)
        return self._transform(src, reversed=self.reversed)

    def transform_inverse(self, dst: PointArrayLike) -> PointArray:
        dst = as_points(dst)
        return self._transform(dst, reversed=not self.reversed)

    def _transform[SRC_TYPE: npt.NDArray | torch.Tensor](
        self, src: SRC_TYPE | None = None, reversed: bool = False
    ) -> SRC_TYPE:
        disp_map = self.displacement
        device = disp_map.device
        H, W = disp_map.shape[1:]

        src_ = src
        if src_ is not None:
            if not isinstance(src_, torch.Tensor):
                src_ = torch.from_numpy(src_)
            src_ = src_.to(disp_map.device)

        if reversed:
            from .utils.torch import inverse_displacement

            if src_ is None:
                src_ = grid_indices((H, W), device="cpu")
            if device != "cpu":
                if not hasattr(self, "__disp_map_cpu"):
                    self.__disp_map_cpu = self.displacement.cpu()
                disp_map = self.__disp_map_cpu
            dst = src_ + inverse_displacement(disp_map.permute(1, 2, 0), src_.cpu(), 50, 0.5).to(device)  # type: ignore
        else:
            if src_ is None:
                src_ = grid_indices((H, W), device=device)
                dst = src_ + disp_map.permute(1, 2, 0)  # type: ignore
            elif not torch.is_floating_point(src_):
                src_[..., 0] = torch.clip(src_[..., 0], 0, H - 1)
                src_[..., 1] = torch.clip(src_[..., 1], 0, W - 1)
                dst = src_ + disp_map.permute(1, 2, 0)[src_[..., 0], src_[..., 1]]  # type: ignore
            else:
                p = src_
                dst = src_ + torch_interp_bilinear(disp_map, p[..., 0], p[..., 1])  # type: ignore

        return dst if isinstance(src, torch.Tensor) else dst.numpy(force=True)  # type: ignore

    def _warp[T: npt.NDArray | torch.Tensor](
        self, src_img: T, src_domain: IntRect, dst_domain: IntRect
    ) -> tuple[T, IntRect]:
        src_img_ = src_img if isinstance(src_img, torch.Tensor) else torch.from_numpy(src_img)
        src_img_ = src_img_.to(self.displacement.device).permute(2, 0, 1)

        grid = grid_indices(dst_domain.shape, device=self.displacement.device)

        grid = self._transform(src=grid, reversed=not self.reversed)
        grid[..., 0] -= src_domain.top
        grid[..., 1] -= src_domain.left

        H, W = src_domain.shape
        grid[..., 0] = torch.clip(grid[..., 0] * (2 / (H - 1)) - 1, -1, 1)
        grid[..., 1] = torch.clip(grid[..., 1] * (2 / (W - 1)) - 1, -1, 1)
        dst = F.grid_sample(src_img_[None, ...], grid[None, ...], align_corners=True).squeeze(0)  # type: ignore

        dst = dst.to(src_img.dtype) if isinstance(src_img, torch.Tensor) else dst.numpy(force=True)
        return dst, dst_domain  # type: ignore


GAUSSIAN_KERNEL_5x5_TORCH: torch.Tensor = (
    torch.tensor(
        [[1, 4, 6, 4, 1], [4, 16, 24, 16, 4], [6, 24, 36, 24, 6], [4, 16, 24, 16, 4], [1, 4, 6, 4, 1]],
        dtype=torch.float32,
    )
    / 256.0
)


def ransac_fit_projection(
    fix: npt.NDArray[np.floating],
    moving: npt.NDArray[np.floating],
    sampling_probability: Optional[Float1DArray] = None,
    initial_projection: Type[Transform] = AffineTransform,
    final_projection: Optional[Type[Transform] | Mapping[int, Type[Transform]]] = None,
    *,
    n: int = 4,
    initial_inliers_tolerance: float = 5,
    min_initial_inliers: int | float = 0.5,
    final_inliers_tolerance: Optional[float] = None,
    max_iterations: int = 300,
    early_stop_mean_error: float = 1,
    early_stop_min_inliers: float = 0.5,
    rng: Optional[np.random.Generator] = None,
) -> tuple[Transform, float, Indices]:
    """
    Estimates a 2D transformation matrix that maps points from ``src`` to ``dst`` using the RANSAC algorithm.

    Parameters
    ----------
        fix: npt.NDArray[np.floating]
            Coordinates of the fix points (N x 2) where N is the number of points.

        moving: npt.NDArray[np.floating]
            Coordinates of the moving points (N x 2) where N is the number of points.

        sampling_probability: Optional[npt.NDArray[np.floating]]
            Probability of sampling each point. If None, all points are sampled with the same probability. Probabilities >= 0 are normalized to unit sum. Points with probability < 0 are always sampled.

        initial_projection: Type[FundusProjection], optional
            The type of projection to use for the initial estimation.

        final_projection: Type[FundusProjection] | dict[int, Type[FundusProjection]], optional
            The type of projection to use for the final estimation.

            - If a dictionary is provided, the key is the minimum number of inliers required to use the corresponding projection.
            - If None (by default), the initial projection is used for the final estimation.

        n: int, optional
            Number of points to sample for each iteration.

        initial_inliers_tolerance: float, optional
            Maximum distance between the transformed points and the destination points to consider them as inliers.

        min_initial_inliers: int | float, optional
            Minimum number of inliers required to consider the transformation as valid. If a float, it is interpreted as a ratio of the total number of points.

        final_inliers_tolerance: float, optional
            Maximum distance between the transformed points and the destination points to consider them as inliers in the final estimation. The returned transformation is the one with the most of such inliers.

        max_iterations: int, optional
            Maximum number of iterations.

        early_stop_mean_error: float, optional
            Mean distance under which the algorithm should stop early.

        early_stop_min_inliers: int | float, optional
            Minimum number of inliers required to stop the algorithm early. If a float, it is interpreted as a ratio of the total number of points.

        rng: np.random.Generator, optional
            Random number generator.

    Returns
    -------
        T: FundusProjection
            The best transformation of type ``final_projection`` found to map the moving points to the fix points.

        error: float
            Mean distance of the best transformation.

        inliers: npt.NDArray[np.integer]
            Indices of the points that are considered inliers.

    Raises
    ------
        ValueError
            If no transformation matches the criteria
    """  # noqa: E501
    assert moving.ndim == 2 and moving.shape[1] == 2, "moving must be a 2D array of 2D coordinates"
    assert moving.shape == fix.shape, "moving and fix must have the same shape"
    N = moving.shape[0]

    if rng is None:
        rng = np.random.default_rng()

    if isinstance(final_projection, Mapping):
        final_projection = {k: v for k, v in final_projection.items() if k <= N}
        final_projection[-1] = initial_projection
    elif final_projection is None:
        final_projection = initial_projection

    initial_inliers_tolerance = initial_inliers_tolerance**2
    final_inliers_tolerance = (
        initial_inliers_tolerance if final_inliers_tolerance is None else final_inliers_tolerance**2
    )
    early_stop_mean_error = early_stop_mean_error**2

    if min_initial_inliers < 1:
        min_initial_inliers = int(min_initial_inliers * (N - n))
    if early_stop_min_inliers < 1:
        early_stop_min_inliers = int(early_stop_min_inliers * (N - n))

    best_T = None
    best_mean_error = np.inf
    best_inliers = np.empty((0,), dtype=int)

    if sampling_probability is not None:
        always_sampled_idx = np.where(sampling_probability < 0)[0]
        sampling_probability[sampling_probability < 0] = 0
        sampling_probability /= sampling_probability.sum()
        n = min(n, N - len(always_sampled_idx))
    else:
        always_sampled_idx = np.array([], dtype=int)

    for _ in range(max_iterations):
        # Sample n points
        if sampling_probability is not None:
            idx = np.concatenate([always_sampled_idx, rng.choice(N, n, replace=False, p=sampling_probability)])
            idx = np.concatenate([idx, np.setdiff1d(np.arange(N), idx)])
        else:
            idx = np.arange(N)
            rng.shuffle(idx)

        # Estimate initial transformation
        iniT, _ = initial_projection.fit(moving[idx[:n]], fix[idx[:n]])

        # Apply initial transformation to all other points and calculate error
        errors = iniT.quadratic_error(moving[idx[n:]], fix[idx[n:]])

        # Check if initial transformation m is valid
        n_inliers = np.sum(errors < initial_inliers_tolerance) + n
        if n_inliers < max(min_initial_inliers + n, len(best_inliers)):
            continue

        # Optimize transformation using all inliers and the final projection
        inliers = np.concatenate([idx[:n], idx[n:][errors < initial_inliers_tolerance]])
        T, mean_error = Transform.fit_to_projection(moving[inliers], fix[inliers], final_projection)
        errors = np.sum((fix - T.transform(moving)) ** 2, axis=1)

        inliers = np.where(errors < final_inliers_tolerance)[0]

        # Save transformation if it is better
        if len(inliers) > len(best_inliers) or mean_error < best_mean_error:
            best_T = T
            best_inliers = inliers
            best_mean_error = mean_error

            # Early stop if the error is below the tolerance
            if best_mean_error < early_stop_mean_error and len(best_inliers) >= early_stop_min_inliers:
                break
    else:
        # If the loop completes without early stopping, recompute the transformation using all best inliers
        T, mean_error = Transform.fit_to_projection(moving[best_inliers], fix[best_inliers], final_projection)
        if mean_error < best_mean_error:
            best_T = T
            best_mean_error = mean_error

    if best_T is None:
        raise ValueError("RANSAC algorithm failed: no transformation matched the criteria")

    return best_T, np.sqrt(best_mean_error), best_inliers
