plugins {
    // Provides build/check/clean/assemble at the root. The Kotlin JS and Wasm targets apply it
    // to the root project anyway (for the Node.js tooling), so registering those tasks by hand
    // would collide.
    base
    alias(libs.plugins.kotlinJvm) apply false
    alias(libs.plugins.kotlinMultiplatform) apply false
    alias(libs.plugins.androidMultiplatformLibrary) apply false
    alias(libs.plugins.kotlinSerialization) apply false
    // Declared once here so yolo-v1 and detection-yolov8-iree share one MavenCentralBuildService class;
    // applied per module only, the two classloaders clash when both publish in one build.
    alias(libs.plugins.vanniktech.mavenPublish) apply false
}

// Root aggregator. The materializer plugin is an included build (see settings.gradle.kts), so the
// lifecycle tasks are forwarded to it explicitly — `./gradlew build` must build and test everything.
listOf("build", "check", "clean", "assemble").forEach { lifecycle ->
    tasks.named(lifecycle) {
        description = "Runs '$lifecycle' in the materializer plugin build and every blueprint module."
        dependsOn(gradle.includedBuild("blueprint-gradle-plugin").task(":$lifecycle"))
        // Lazily: blueprint modules register their lifecycle tasks when they are configured, after this script.
        dependsOn(provider { subprojects.mapNotNull { it.tasks.findByName(lifecycle) } })
    }
}
