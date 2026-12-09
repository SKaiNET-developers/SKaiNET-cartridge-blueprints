package sk.ainet.cartridge.blueprint.core

import kotlinx.serialization.json.JsonObject
import sk.ainet.cartridge.blueprint.model.Blueprint
import sk.ainet.cartridge.blueprint.model.MaterializationException
import sk.ainet.cartridge.blueprint.model.Output
import sk.ainet.cartridge.blueprint.model.Profile

/**
 * The descriptor of the pack a blueprint and a profile produce, with what it was computed from.
 *
 * One implementation for its two readers: the [Materializer], which writes it into the pack, and the
 * `blueprintResolveDescriptor` task, which hands it to a native runtime to embed (`ctg_descriptor_json`). A
 * runtime that embedded a descriptor resolved any other way would not return the one its pack carries.
 */
object PackDescriptor {

    /** Something an output derives from: a source of the blueprint or an input of the profile. */
    data class Upstream(val label: String, val license: String)

    data class Resolved(
        val descriptor: JsonObject,
        val effectiveLicense: String,
        val inputs: Map<String, ResolvedInput>,
        /** The outputs the profile's flavors select, each with what it derives from. */
        val outputs: Map<Output, List<Upstream>>,
    )

    /**
     * Checks the profile against the blueprint, the license acceptances and the inputs, then resolves the
     * descriptor with the effective license over everything the selected outputs derive from.
     */
    fun resolve(blueprint: Loaded<Blueprint>, profile: Loaded<Profile>): Resolved {
        val bp = blueprint.value
        val pf = profile.value
        Documents.requireMatch(blueprint, profile)
        LicenseGate.check(bp, pf)
        val inputs = InputResolver.resolve(blueprint, profile)
        val outputs = bp.outputs.filter { it.flavor == null || it.flavor in pf.flavors }.associateWith { upstream(bp, it, inputs) }
        val effective = EffectiveLicense.compute(bp.license, outputs.values.flatten().map { it.license })
        return Resolved(DescriptorResolver.resolve(bp, pf, effective), effective, inputs, outputs)
    }

    private fun upstream(bp: Blueprint, output: Output, inputs: Map<String, ResolvedInput>): List<Upstream> =
        output.derivedFrom.map { name ->
            bp.source(name)?.let { Upstream("${it.uri}@${it.revision}", it.license) }
                ?: inputs[name]?.let { Upstream("input:$name", it.license) }
                ?: throw MaterializationException(
                    "Output '${output.path}' is derived_from '$name', which is neither a source of this blueprint " +
                        "nor an input supplied by the profile.",
                )
        }
}
