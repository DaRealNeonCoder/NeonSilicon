import React from "react";
import { Composition } from "remotion";
import { Explainer, EXPLAINER_FPS, EXPLAINER_FRAMES } from "./explainer/Explainer";
import { H, W } from "./explainer/kit";

export const RemotionRoot: React.FC = () => (
  <>
    <Composition
      id="NeonSiliconExplainer"
      component={Explainer}
      durationInFrames={EXPLAINER_FRAMES}
      fps={EXPLAINER_FPS}
      width={W}
      height={H}
    />
  </>
);
