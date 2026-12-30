"""Emit actual native raster channels for five bounded synthetic scenes."""

from src.raster.pipeline import rasterize_scene
from src.core.config import RenderConfig, CameraConfig
from src.scene.gaussian import Gaussian3D
from src.scene.gaussian_cloud import GaussianCloud
from src.scene.camera import PinholeCamera
from src.math.vector import Vec3f
from src.math.quaternion import Quatf
from std.collections import List

def coefficients(red: Bool) -> List[Float32]:
    var sh = List[Float32]()
    if red:
        sh.append(1.77245385)
        sh.append(-1.77245385)
        sh.append(-1.77245385)
    else:
        sh.append(-1.77245385)
        sh.append(-1.77245385)
        sh.append(1.77245385)
    for _ in range(45):
        sh.append(0.0)
    return sh^

def main() raises:
    var cfg = CameraConfig(width=17, height=13, focal_x=10.0, focal_y=10.0, principal_x=8.5, principal_y=6.5)
    var camera = PinholeCamera(cfg, Vec3f(0.0), Quatf.identity())
    for case_id in range(5):
        var cloud = GaussianCloud()
        var front = Gaussian3D(Vec3f(0.0, 0.0, 5.0), Vec3f(0.5), Quatf.identity(), 0.25)
        var back = Gaussian3D(Vec3f(0.0, 0.0, 10.0), Vec3f(1.0), Quatf.identity(), 0.5)
        if case_id == 4:
            cloud.add_gaussian(back, coefficients(False))
            cloud.add_gaussian(front, coefficients(True))
        elif case_id >= 1:
            cloud.add_gaussian(front, coefficients(True))
            if case_id >= 2:
                cloud.add_gaussian(back, coefficients(False))
        for variant in range(2):
            var tw = 4 if variant == 0 else 7
            var th = 3 if variant == 0 else 5
            var output = rasterize_scene(cloud, camera, RenderConfig(tile_width=tw, tile_height=th, white_background=(case_id == 0 or case_id == 3)))
            print("SCENE", case_id, variant, output.visible_splats, output.total_splat_instances)
            for y in range(13):
                for x in range(17):
                    var idx = y * 17 + x
                    var rgb = output.get_pixel_rgb(x, y)
                    print("PIXEL", case_id, variant, x, y, rgb.x, rgb.y, rgb.z, output.opacity_buffer.get(idx), output.depth_buffer.get(idx))
